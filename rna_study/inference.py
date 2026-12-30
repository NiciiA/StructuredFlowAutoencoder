"""Compute posterior and generated pools once. Indices always refer to CPA file rows."""

import json
import time

import numpy as np
import torch
from torch.distributions import Normal

from .data import atomic, save_json, sha
from .fit import batches, restore


def encode(net, kind, x):
    if kind == "latentfm":
        z = net.autoencoder.encoder(x)
        return z, z, None
    if kind == "vae":
        mu, lv = net.encode(x)
        q = Normal(mu, (0.5 * lv).exp())
    else:
        q = net.rt(x)
    sample = q.sample()
    return q.mean, sample, q.log_prob(sample).sum(-1)


def decode(net, kind, z, noise):
    if kind == "sfa":
        return net.vt.decode(noise, z)
    if kind == "vae":
        return net.decoder(z) + noise
    return net.autoencoder.decoder(z)


@torch.no_grad()
def infer(net, kind, d, c):
    data = {}
    cols = ("mean", "sample", "logq")
    # Use the same evaluation noise across training seeds.
    torch.manual_seed(1100000 + c["evaluation_seed"])
    # No model ever touches the unused cells in a smoke run.
    ids = np.concatenate((d.train, d.eval_ids))
    for ix, key in enumerate(cols):
        if key == "logq" and kind == "latentfm":
            continue
        shape = (len(d.x), c["latent_dim"]) if ix < 2 else (len(d.x),)
        data[key] = np.full(shape, np.nan)
    start = 0
    for x in batches(d.x, ids, c["batch"]):
        rows = ids[start : start + len(x)]
        for name, value in zip(cols, encode(net, kind, x)):
            if value is not None:
                data[name][rows] = value.numpy()
        start += len(x)
    for arr in data.values():
        if not np.isfinite(arr[ids]).all():
            raise FloatingPointError("Non-finite latent value")
    data["rows"] = ids
    data["cell_ids"] = d.ids[ids]
    data["eval_rows"] = d.eval_ids
    data["reference_rows"] = d.reference
    # Draw once and take nested prefixes for all N. Posterior and prior labels
    # are kept separate, including the unit-variance observation model for VAE.
    for i, (name, rows) in enumerate(
        [("paired", d.eval_ids), ("posterior_train", d.reference), ("prior", d.reference)]
    ):
        print(f"  {name} · {len(rows)}")
        torch.manual_seed(1300000 + i * 1000 + c["evaluation_seed"])
        out = []
        decoder_means = []
        for j in range(0, len(rows), c["eval_batch"]):
            pick = rows[j : j + c["eval_batch"]]
            if name != "prior":
                z = torch.from_numpy(data["sample"][pick])
            elif kind == "latentfm":
                z = net.flow.sample(len(pick), c["flow_steps"])
            else:
                z = torch.randn(len(pick), c["latent_dim"], dtype=torch.float64)
            noise = torch.randn(len(pick), 5000, dtype=torch.float64)
            generated = decode(net, kind, z, noise)
            if not torch.isfinite(generated.float()).all():
                raise FloatingPointError("Non-finite generated " + name)
            out.append(generated.float().numpy())
            if kind == "vae":
                decoder_means.append((generated - noise).float().numpy())
        data[name] = np.concatenate(out)
        if decoder_means:
            data[name + "_decoder_mean"] = np.concatenate(decoder_means)
    return data


def cached(kind, seed, d, c, folder, run_id):
    model_info = json.loads((folder / "trained.json").read_text())
    if model_info["run_id"] != run_id or model_info["smoke"] != c["smoke"]:
        raise ValueError("Training and inference protocol differ")
    path, mark = folder / "samples.npz", folder / "samples.json"
    if mark.exists() and path.exists():
        info = json.loads(mark.read_text())
        if (
            info["run_id"] == run_id
            and info["best"] == model_info["best_sha256"]
            and sha(path) == info["sha256"]
        ):
            with np.load(path, allow_pickle=False) as arrays:
                cache = {name: arrays[name] for name in arrays.files}
            if (
                np.array_equal(cache["eval_rows"], d.eval_ids)
                and np.array_equal(cache["reference_rows"], d.reference)
                and np.array_equal(cache["cell_ids"], d.ids[cache["rows"]])
            ):
                print("  Reusing verified latent representations and generated samples.")
                return cache
    start = time.monotonic()
    net = restore(kind, seed, folder, run_id, c)
    data = infer(net, kind, d, c)
    with atomic(path) as tmp:
        with tmp.open("wb") as f:
            np.savez(f, **data)
    save_json(
        mark,
        dict(
            run_id=run_id,
            best=model_info["best_sha256"],
            sha256=sha(path),
            seconds=time.monotonic() - start,
            smoke=c["smoke"],
        ),
    )
    return data
