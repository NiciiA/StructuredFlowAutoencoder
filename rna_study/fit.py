"""CPU training of the released SFA networks and the two local baselines.

Epoch-specific randomness and atomic checkpoints make a restart independent of
the order in which the other models ran. No cell labels enter a network loss.
"""

import contextlib
import copy
import math
import signal
import time

import numpy as np
import torch
from sfa import FlowMatchingLoss, GaussianPrior
from sfa_llk import LLK
from torch import nn
from torch.distributions import Normal

from models.baselines import VAE, LatentFM

from .data import atomic, csv, save_json, sha


def network(kind, c):
    z, w = c["latent_dim"], c["width"]
    if kind == "sfa":
        vt = LLK(
            5000,
            z,
            model="mlp_high",
            hidden_features=[w] * 3,
            hidden_dim=w,
            fct=nn.Softplus(),
            freqs=20,
        )
        rt = GaussianPrior(5000, z, hidden_features=[], freqs=2, fct=nn.Softplus())
        prior = Normal(torch.zeros(z, dtype=torch.float64), torch.ones(z, dtype=torch.float64))
        return FlowMatchingLoss(vt, rt, prior, fixz=True, alpha=0.0, estimator="single").double()
    if kind == "latentfm":
        return LatentFM(5000, z, [w, w], [w, w]).double()
    if kind == "vae":
        return VAE(5000, z, [w, w]).double()
    raise ValueError(kind)


def stages(kind):
    return ["autoencoder", "flow"] if kind == "latentfm" else [kind]


def loss(net, stage, x):
    if stage == "sfa":
        return net(x)
    if stage == "vae":
        return net.loss(x)[0]
    if stage == "autoencoder":
        return (net.autoencoder(x) - x).square().sum(-1).mean()
    if stage != "flow":
        raise ValueError(stage)
    with torch.no_grad():
        z = net.autoencoder.encoder(x)
    return net.flow.loss(z)


def learning_rate(c, stage, epoch):
    if stage == "vae" and epoch > c["vae_lr_after_epoch"]:
        return c["vae_late_lr"]
    if stage != "sfa":
        return c["lr"]
    # Same 5 warmup steps and subsequent epoch cosine as the Mac HVG profile.
    if epoch <= 5:
        return 1e-5 + (c["lr"] - 1e-5) * (epoch - 1) / 5
    return c["lr"] * (1 + math.cos(math.pi * (epoch - 6) / c["epochs"]["sfa"])) / 2


def batches(x, ids, n):
    for i in range(0, len(ids), n):
        yield torch.from_numpy(x[ids[i : i + n]]).double()


def save_weights(path, payload):
    with atomic(path) as tmp:
        torch.save(payload, tmp)


def read_weights(path, signature):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != signature:
        raise ValueError("Checkpoint/config or split mismatch: " + str(path))
    return state


@contextlib.contextmanager
def finish_epoch():
    flag = [False]

    def request_pause(signum, frame):
        if flag[0]:
            raise KeyboardInterrupt
        flag[0] = True
        print(
            "\nPausing after this epoch and saving progress. Press Ctrl+C again to exit immediately."
        )

    previous = signal.signal(signal.SIGINT, request_pause)
    try:
        yield flag
    finally:
        signal.signal(signal.SIGINT, previous)


def fit_stage(net, stage, seed, cohort, c, folder, signature, progress):
    folder.mkdir(parents=True, exist_ok=True)
    best_file, resume_file = folder / "best.pt", folder / "resume.pt"
    epochs = c["epochs"][stage]
    if best_file.exists():
        saved = read_weights(best_file, signature)
        if saved["epochs"] != epochs:
            raise ValueError("Previous run has another epoch budget")
        net.load_state_dict(saved["net"])
        csv(folder / "epochs.csv", saved["history"])
        return saved["summary"]

    if stage in ("autoencoder", "flow"):
        net.autoencoder.requires_grad_(stage == "autoencoder")
        net.flow.requires_grad_(stage == "flow")
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["weight_decay"])
    history = []
    best, best_at, best_val = None, 0, float("inf")
    if resume_file.exists():
        state = read_weights(resume_file, signature)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        best_at, best_val = state["best_at"], state["best_val"]
        del state
        if stage == "vae" and any(
            row["lr"] != learning_rate(c, stage, row["epoch"]) for row in history
        ):
            raise ValueError("Saved VAE learning rates disagree with the configured schedule.")
        start = len(history) + 1
        print(
            f"  {stage} resuming at epoch {start}/{epochs} · lr {learning_rate(c, stage, start):g}"
        )
    with finish_epoch() as pause:
        for epoch in range(len(history) + 1, epochs + 1):
            t0 = time.monotonic()
            # A restored optimizer holds the previous epoch's rate until this point.
            lr = learning_rate(c, stage, epoch)
            for group in opt.param_groups:
                group["lr"] = lr
            order = np.random.default_rng([seed, epoch]).permutation(cohort.train)
            torch.manual_seed(100000 * (1 + seed) + epoch)
            total = 0.0
            net.train()
            for x in batches(cohort.x, order, c["batch"]):
                opt.zero_grad(set_to_none=True)
                value = loss(net, stage, x)
                if not torch.isfinite(value):
                    raise FloatingPointError(f"{stage} non-finite train loss at epoch {epoch}")
                value.backward()
                nn.utils.clip_grad_norm_(
                    params, 1.0 if stage == "sfa" else math.inf, error_if_nonfinite=True
                )
                opt.step()
                total += value.item() * len(x)
            net.eval()
            # Common validation noise per epoch. Validation alone chooses the checkpoint.
            torch.manual_seed(65000000 + seed)
            with torch.no_grad():
                val = sum(
                    loss(net, stage, x).item() * len(x)
                    for x in batches(cohort.x, cohort.g["val"], c["batch"])
                ) / len(cohort.g["val"])
            if not math.isfinite(val):
                raise FloatingPointError(f"{stage} non-finite validation loss at epoch {epoch}")
            if val < best_val:
                best_at, best_val = epoch, val
                best = copy.deepcopy(net.state_dict())
            row = dict(
                epoch=epoch,
                train_loss=total / len(order),
                val_loss=val,
                lr=lr,
                steps=math.ceil(len(order) / c["batch"]),
                wall_s=time.monotonic() - t0,
            )
            history.append(row)
            csv(folder / "epochs.csv", history)
            progress(stage, epoch, epochs, best_at, val)
            if epoch < epochs:

                def checkpoint():
                    save_weights(
                        resume_file,
                        dict(
                            signature=signature,
                            net=net.state_dict(),
                            optimizer=opt.state_dict(),
                            best=best,
                            history=history,
                            best_at=best_at,
                            best_val=best_val,
                        ),
                    )

                periodic = epoch % c["save_every"] == 0
                if periodic:
                    checkpoint()
                if pause[0]:
                    if not periodic:
                        checkpoint()
                    raise KeyboardInterrupt
    net.load_state_dict(best)
    summary = dict(
        stage=stage,
        epochs=epochs,
        best_epoch=best_at,
        best_val=best_val,
        steps=sum(row["steps"] for row in history),
        trainable_params=sum(p.numel() for p in params),
        seconds=sum(row["wall_s"] for row in history),
    )
    save_weights(
        best_file,
        dict(signature=signature, epochs=epochs, net=best, history=history, summary=summary),
    )
    resume_file.unlink(missing_ok=True)
    if pause[0]:
        raise KeyboardInterrupt
    return summary


def train(kind, seed, cohort, c, folder, run_id, progress):
    torch.manual_seed(seed)
    net = network(kind, c)
    info = []
    for stage in stages(kind):
        sig = f"{run_id}/{kind}/{seed}/{stage}"
        if stage == "flow":
            sig += "/" + sha(folder / "autoencoder/best.pt")
        info.append(fit_stage(net, stage, seed, cohort, c, folder / stage, sig, progress))
    path = folder / stages(kind)[-1] / "best.pt"
    summary = dict(
        model=kind,
        seed=seed,
        smoke=c["smoke"],
        stages=info,
        run_id=run_id,
        parameters=sum(p.numel() for p in net.parameters()),
        best_sha256=sha(path),
        seconds=sum(i["seconds"] for i in info),
    )
    save_json(folder / "trained.json", summary)
    return summary


def restore(kind, seed, folder, run_id, c):
    import json

    summary = json.loads((folder / "trained.json").read_text())
    stage = stages(kind)[-1]
    path = folder / stage / "best.pt"
    if summary["best_sha256"] != sha(path):
        raise ValueError("Checkpoint checksum failed: " + str(path))
    sig = f"{run_id}/{kind}/{seed}/{stage}"
    if stage == "flow":
        sig += "/" + sha(folder / "autoencoder/best.pt")
    net = network(kind, c)
    net.load_state_dict(read_weights(path, sig)["net"])
    return net.eval()
