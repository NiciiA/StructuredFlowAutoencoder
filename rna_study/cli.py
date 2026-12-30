"""RNA-only experiment controller."""

import argparse
import fcntl
import hashlib
import json
import platform
import shutil
import sys
import tempfile
import traceback
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from .data import CONFIG, MODELS, ROOT, Cohort, atomic, config, csv, save_json, sha

OUT = ROOT / "results" / "rna"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def jobs(c):
    return [(kind, seed) for seed in c["seeds"] for kind in MODELS]


def path_for(base, kind, seed):
    return base / f"seed_{seed}" / kind


def manifest(c):
    files = [
        ROOT / x
        for x in (
            "rna",
            "src_sfa/sfa.py",
            "src_sfa/scfm.py",
            "src_sfa/sfa_llk.py",
            "src_sfa/compat.py",
            "models/nn.py",
            "models/baselines.py",
            "src_sfa/evaluation_baselines.py",
        )
    ]
    files += sorted((ROOT / "rna_study").glob("*.py"))
    packages = [
        "torch",
        "torchdiffeq",
        "numpy",
        "scipy",
        "scikit-learn",
        "umap-learn",
        "anndata",
        "h5py",
        "pandas",
        "matplotlib",
        "pytorch-lightning",
    ]
    info = dict(
        config=c,
        sources={str(p.relative_to(ROOT)): sha(p) for p in files},
        dependencies={p: version(p) for p in packages},
        python=platform.python_version(),
        dtype="float64",
        device="cpu",
        threads=4,
        yaml_sha256=sha(CONFIG),
    )
    info["run_id"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return info


def state(root, status, message, **extra):
    save_json(root / "status.json", dict(time=now(), status=status, message=message, **extra))
    print(f"[{now()[11:19]}] {message}")


@contextmanager
def lock():
    with (ROOT / ".runtime/rna.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "An RNA job is running. Use ./rna status in another terminal to check progress."
            )
        yield


def show_status(c):
    if (OUT / "status.json").is_file():
        last = json.loads((OUT / "status.json").read_text())
        print(last["time"], last["status"], last["message"])
    completed = [
        (model, seed)
        for model, seed in jobs(c)
        if (path_for(OUT / "models", model, seed) / "trained.json").exists()
    ]
    print(f"Full training runs completed {len(completed)}/{len(jobs(c))}")
    if completed:
        print(", ".join(f"{k} seed {s}" for k, s in completed))
    if (OUT / "index.html").is_file():
        print("Report", OUT / "index.html")


def validate(c, frames):
    import numpy as np

    n = len(jobs(c))
    table = frames["02_clusters/scores"]
    if (
        len(table) != n * (len(c["cluster_counts"]) * c["kmeans_repeats"] + 2)
        or not np.isfinite(table[["nmi", "ari"]].values).all()
    ):
        raise RuntimeError("Missing clustering rows")
    if len(frames["03_annotations/scores"]) != n * 5 * c["kmeans_repeats"]:
        raise RuntimeError("Missing annotation rows")
    splits = frames["04_splits/scores"]
    valid = splits.split != "ood_B"
    if (
        len(splits) != n * (2 * c["resamples"] + 5)
        or not splits.loc[valid, "nmi"].notna().all()
        or not splits.loc[~valid, ["nmi", "ari"]].isna().to_numpy().all()
        or not (splits.loc[~valid, "n_labels"] == 1).all()
    ):
        raise RuntimeError("Unexpected protocol or OOD metrics")
    if not c["smoke"] and set(splits.loc[splits.split == "test", "n"]) != {500}:
        raise RuntimeError("Expected 500 final cells")
    first = table[
        (table.km_seed == c["kmeans_first_seed"])
        & (table.representation == "draw")
        & table.k.isin([7, 8])
    ]
    check = first.merge(
        splits[splits.split == "test"], on=["model", "seed", "k"], validate="one_to_one"
    )
    if len(check) != n * 2 or any(
        not np.allclose(check[v + "_x"], check[v + "_y"]) for v in ["nmi", "ari"]
    ):
        raise RuntimeError("The two fixed-holdout clustering protocols disagree")
    sizes = frames["05_vendi/scores"]
    if (
        len(sizes) != (8 * len(c["seeds"]) + 1) * len(c["vendi_sizes"])
        or not (sizes.vendi <= sizes.n + 1e-4).all()
    ):
        raise RuntimeError("Unexpected Vendi scores")
    probes = frames["06_probes/scores"]
    if (
        len(probes) != (n + 1) * 10
        or not (probes.loc[probes.subset == "all", "status"] == "ok").all()
    ):
        raise RuntimeError("Missing linear probes")


def analyze(root, models, d, c, run_id):
    from . import metrics as m
    from .figures import projection, report, study_plots
    from .inference import cached

    records = defaultdict(list)

    def add(key, model, seed, rows):
        records[key].extend(dict(model=model, seed=seed, **r) for r in rows)

    state(root, "analysis", "Computing the real-data Vendi score and fitting the PCA baseline.")
    add("05_vendi/scores", "real", -1, m.size_study(d, None, c))
    pca = m.pca_baseline(d, c)
    add("06_probes/scores", "pca", -1, m.linear_probes(d, pca))
    projection(root, d, c, "pca", -1, pca[d.test])
    for i, (kind, seed) in enumerate(jobs(c), 1):
        state(root, "analysis", f"Analyzing {i}/{len(jobs(c))} · {kind} seed {seed}")
        folder = path_for(models, kind, seed)
        data = cached(kind, seed, d, c, folder, run_id)
        rows, ann, tbl, neighbors = m.cluster_studies(d, data, c)
        add("02_clusters/scores", kind, seed, rows)
        add("02_clusters/assignments", kind, seed, tbl)
        add("03_annotations/scores", kind, seed, ann)
        add("03_annotations/T_neighbors", kind, seed, neighbors)
        add("04_splits/scores", kind, seed, m.protocols(d, data, c))
        add("05_vendi/scores", kind, seed, m.size_study(d, data, c))
        add("06_probes/scores", kind, seed, m.linear_probes(d, data["mean"]))
        projection(root, d, c, kind, seed, data["sample"][d.test])
        del data
    frames = m.summarize(root, records, c)
    validate(c, frames)
    state(root, "plots", "Preparing figures and summaries for all six experiments.")
    study_plots(root, frames, c)
    report(root, c)
    return {key: len(df) for key, df in frames.items()}


def pipeline(action, root, models, c, info):
    from .figures import audit_plots

    state(root, "audit", "Checking the Kang dataset, all eight labels and split membership.")
    d = Cohort(c)
    audit = d.audit(root, c)
    audit_plots(root, d, c)
    print("Cells per split", {k: len(v) for k, v in d.g.items()})
    if action == "audit":
        state(root, "audited", f"Data audit complete. No models were trained. Output at {root}")
        return
    import torch

    from .fit import learning_rate, stages, train

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows = []
    for i, (kind, seed) in enumerate(jobs(c), 1):
        label = f"{i}/{len(jobs(c))} · {kind} seed {seed}"
        folder = path_for(models, kind, seed)

        def progress(stage, epoch, total, best, val):
            state(
                root,
                "training",
                f"{label} · {stage} {epoch}/{total} · lr {learning_rate(c, stage, epoch):.6g}"
                f" · val {val:.6g} · best {best}",
            )

        marker = folder / "trained.json"
        if marker.exists():
            summary = json.loads(marker.read_text())
            if (
                summary["run_id"] != info["run_id"]
                or sha(folder / stages(kind)[-1] / "best.pt") != summary["best_sha256"]
            ):
                raise ValueError(f"Training record or checkpoint verification failed in {folder}")
            print(f"Skipping completed run {label}")
        elif action == "analyze":
            raise ValueError("Some models still need training. Use ./rna run to continue.")
        else:
            state(root, "training", "Training " + label)
            summary = train(kind, seed, d, c, folder, info["run_id"], progress)
        for stage in summary["stages"]:
            if c["smoke"] and (stage["steps"] != 2 or stage["epochs"] != 1):
                raise RuntimeError("Smoke limits failed")
            rows.append(dict(model=kind, seed=seed, **stage))
            with atomic(root / "training_curves" / f"{kind}_{seed}_{stage['stage']}.csv") as tmp:
                shutil.copyfile(folder / stage["stage"] / "epochs.csv", tmp)
        csv(root / "training.csv", rows)
    if action == "train":
        state(
            root,
            "trained",
            "Training complete. Use ./rna run to evaluate the models and build the report.",
        )
        return
    counts = analyze(root, models, d, c, info["run_id"])
    if manifest(c)["run_id"] != info["run_id"]:
        raise ValueError("Source files or settings changed during the run.")
    save_json(
        root / "complete.json",
        dict(
            run_id=info["run_id"],
            smoke=c["smoke"],
            finished=now(),
            training_stages=rows,
            roles=audit["roles"],
            rows=counts,
        ),
    )
    state(
        root,
        "complete",
        (
            "Smoke test passed. Metrics are for verification only. "
            if c["smoke"]
            else "All six experiments are complete. "
        )
        + f"Report {root / 'index.html'}",
    )


def main():
    parser = argparse.ArgumentParser(description="Run the Kang RNA experiments only.")
    parser.add_argument(
        "action",
        nargs="?",
        default="plan",
        choices=["plan", "status", "audit", "smoke", "run", "train", "analyze"],
    )
    action = parser.parse_args().action
    c = config(action == "smoke")
    if action == "status":
        return show_status(c)
    if action == "plan":
        print("Kang RNA · Experiment plan only. No training started.")
        print("SFA / Latent FM / VAE · training seeds", c["seeds"], "·", len(jobs(c)), "runs")
        print("Epochs per stage", c["epochs"], "· CPU float64 · batch", c["batch"])
        print(
            f"VAE learning rate {c['lr']:g} through epoch {c['vae_lr_after_epoch']},"
            f" then {c['vae_late_lr']:g} for all seeds."
        )
        print(
            "01 Data audit   02 Cluster count   03 Annotations   04 Splits   05 Vendi   06 Linear probes"
        )
        print("./rna run      Train, evaluate and build the report. Completed runs are skipped.")
        print(
            "./rna status   Check progress     ./rna smoke   Test the pipeline     ./rna audit   Check the data"
        )
        print("Study results", OUT)
        return
    with lock():
        root = OUT
        if action == "smoke":
            root = OUT.parent / "rna_smoke" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        if action == "audit":
            root = OUT.parent / "rna_audit"
        info = manifest(c)
        record = root / "manifest.json"
        if action == "analyze" and not record.exists():
            raise SystemExit("No full training run found. Use ./rna run to begin.")
        if record.exists() and action != "audit":
            if json.loads(record.read_text())["run_id"] != info["run_id"]:
                raise SystemExit(
                    "The environment, code or configuration has changed. Restore the original setup to resume, or rename the previous results directory before starting a new study."
                )
            previous = (
                json.loads((root / "status.json").read_text())
                if (root / "status.json").exists()
                else {}
            )
            if (
                action in ("run", "train")
                and previous.get("status") == "complete"
                and (root / "complete.json").exists()
                and (root / "index.html").exists()
            ):
                print("The study is complete. Use ./rna analyze to rebuild the report.")
                return show_status(c)
        print("Results directory", root, "· %.1f GiB free" % (shutil.disk_usage(ROOT).free / 2**30))
        save_json(record, info)
        if c["smoke"]:
            print(
                "Smoke test only. Each stage uses two training batches. Validation subsets stand in for the test and OOD splits."
            )
        tmp = (
            tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
            if c["smoke"]
            else nullcontext(root / "models")
        )
        try:
            with tmp as base:
                pipeline(action, root, Path(base), c, info)
        except KeyboardInterrupt:
            state(
                root,
                "paused",
                "Paused. "
                + (
                    "Temporary smoke-test weights are discarded."
                    if c["smoke"]
                    else "Use ./rna run to resume."
                ),
            )
            sys.exit(130)
        except Exception as exc:
            with (root / "errors.log").open("a") as f:
                print(now(), file=f)
                traceback.print_exc(file=f)
            state(root, "failed", f"Run failed ({exc}). See {root / 'errors.log'}")
            raise


if __name__ == "__main__":
    main()
