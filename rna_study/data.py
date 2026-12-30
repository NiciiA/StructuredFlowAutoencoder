"""Frozen CPA input, mutually exclusive memberships and paired evaluations."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/rna_study.yml"
MODELS = ("sfa", "latentfm", "vae")
LABELS = ["CD14 Mono", "CD4 T", "T", "CD8 T", "B", "DC", "CD16 Mono", "NK"]
EXPECTED = dict(zip(LABELS, [4362, 4266, 633, 814, 1366, 472, 1044, 619]))


def config(smoke=False):
    c = yaml.safe_load(CONFIG.read_text())
    c["smoke"] = smoke
    if smoke:
        # Keep the actual 5,000 input genes, latent dimensionality and network widths.
        c.update(
            seeds=[0],
            epochs={k: 1 for k in c["epochs"]},
            kmeans_repeats=2,
            resamples=2,
            vendi_sizes=[16, 32, 64],
        )
    return c


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".part")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, data):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv(path, data, index=False):
    with atomic(path) as tmp:
        pd.DataFrame(data).to_csv(tmp, index=index, encoding="utf-8-sig")


def groups(obs, c):
    split = obs.split_B.to_numpy()
    idx = np.random.default_rng(c["split_seed"]).permutation(np.flatnonzero(split == "valid"))
    cut = c["holdout"]
    result = dict(
        train=np.flatnonzero(split == "train"),
        val=idx[cut:],
        test=idx[:cut],
        ood=np.flatnonzero(split == "ood"),
    )
    if [len(v) for v in result.values()] != [11576, 726, 500, 774]:
        raise ValueError("CPA split or holdout changed")
    if c["smoke"]:
        # Holdout and OOD are never passed to any model in smoke mode.
        # Use disjoint validation subsets including a B-only proxy for the OOD branch.
        pool = result["val"]
        b = pool[obs.cell_type.to_numpy()[pool] == "B"]
        other = pool[~np.isin(pool, b[:8])]
        from sklearn.model_selection import train_test_split

        rest, check = train_test_split(
            other,
            test_size=128,
            random_state=123,
            stratify=obs.seurat_annotations.to_numpy()[other],
        )
        # Ensure the small proxy contains every fine annotation.
        if len(set(obs.seurat_annotations.iloc[check])) != 10:
            raise ValueError("Smoke sample lacks one of the ten annotations")
        train = np.random.default_rng(42).permutation(result["train"])[:512]
        result = dict(train=train, val=rest[:128], test=check, ood=b[:8])
    joined = np.concatenate(list(result.values()))
    if len(np.unique(joined)) != len(joined) or (not c["smoke"] and len(joined) != len(obs)):
        raise ValueError("Overlapping or incomplete RNA partitions")
    for key in ("train", "val", "test"):
        if set(obs.cell_type.iloc[result[key]]) != set(LABELS):
            raise ValueError("Missing cell type in " + key)
    if set(obs.cell_type.iloc[result["ood"]]) != {"B"}:
        raise ValueError("Expected B-only OOD partition")
    return result


class Cohort:
    def __init__(self, c):
        import anndata as ad

        path = ROOT / c["file"]
        if not path.is_file() or sha(path) != c["sha256"]:
            raise ValueError("Missing or changed CPA Kang data. Check " + str(path))
        data = ad.read_h5ad(path, backed="r")
        try:
            self.obs = data.obs.copy()
            self.genes = data.var_names.to_numpy(dtype=str)
            if (
                data.shape != (13576, 5000)
                or not data.obs_names.is_unique
                or not data.var_names.is_unique
                or not data.var.highly_variable.all()
            ):
                raise ValueError("Unexpected cell or HVG indices")
            # No re-normalization. Do not copy the counts layer into model inputs.
            self.x = np.asarray(data.X[:], dtype=np.float32)
        finally:
            data.file.close()
        o = self.obs
        if not np.isfinite(self.x).all() or self.x.min() < 0:
            raise ValueError("Invalid expression values")
        if (
            o[["cell_type", "seurat_annotations", "condition", "split_B"]].isna().any().any()
            or o.cell_type.value_counts().to_dict() != EXPECTED
            or o.condition.value_counts().to_dict() != {"stimulated": 7217, "ctrl": 6359}
            or o.seurat_annotations.nunique() != 10
            or not ((o.cell_type == "T") == (o.seurat_annotations == "T activated")).all()
            or not (
                (o.split_B == "ood") == ((o.cell_type == "B") & (o.condition == "stimulated"))
            ).all()
        ):
            raise ValueError("Unrecognized CPA labels or condition assignment")
        self.labels = o.cell_type.to_numpy(dtype=str)
        self.fine = o.seurat_annotations.to_numpy(dtype=str)
        self.condition = o.condition.to_numpy(dtype=str)
        self.g = groups(o, c)
        self.pool = np.concatenate([self.g["test"], self.g["val"]])
        self.eval_ids = np.concatenate([self.pool, self.g["ood"]])
        self.train = self.g["train"]
        self.test = self.g["test"]
        rng = np.random.default_rng(c["evaluation_seed"])
        self.resamples = [
            rng.choice(self.pool, len(self.test), replace=False) for _ in range(c["resamples"])
        ]
        self.reference = rng.choice(self.train, max(c["vendi_sizes"]), replace=False)
        self.ids = self.obs.index.to_numpy(dtype=str)
        self.smoke = c["smoke"]

    def audit(self, root, c):
        folder = root / "01_audit"
        o = self.obs
        counts = o.cell_type.value_counts().rename_axis("cell_type").reset_index(name="n")
        counts["fraction"] = counts.n / len(o)
        csv(folder / "cell_counts.csv", counts)
        for key in ("split_B", "seurat_annotations", "condition"):
            csv(folder / (key + ".csv"), pd.crosstab(o.cell_type, o[key]), index=True)
        csv(
            folder / "cell_condition_split.csv",
            o.groupby(["cell_type", "condition", "split_B"], observed=False)
            .size()
            .reset_index(name="n"),
        )
        csv(folder / "original_id.csv", pd.crosstab(o["orig.ident"], o.condition), index=True)
        roles = np.full(len(o), "unused", dtype=object)
        for key, ids in self.g.items():
            roles[ids] = key if not self.smoke else "proxy_" + key
        meta = o[["cell_type", "seurat_annotations", "condition", "split_B"]].copy()
        meta.insert(0, "cell_id", self.ids)
        meta.insert(0, "row", np.arange(len(o)))
        meta["role"] = roles
        csv(folder / "memberships.csv", meta)
        csv(folder / "role_counts.csv", pd.crosstab(meta.cell_type, meta.role), index=True)
        csv(folder / "genes.csv", {"gene": self.genes})
        csv(folder / "paired_draws.csv", np.stack(self.resamples).T)
        csv(folder / "vendi_reference.csv", {"row": self.reference})
        result = dict(
            shape=list(self.x.shape),
            input_sha256=c["sha256"],
            smoke=self.smoke,
            cells=EXPECTED,
            split_B=o.split_B.value_counts().to_dict(),
            split_seed=c["split_seed"],
            original_identifiers=sorted(o["orig.ident"].unique()),
            patient_grouped=False,
            input="CPA adata.X, HVGs preselected upstream",
            mapping={
                "paper_text": 7,
                "release_k": 7,
                "CPA_cell_type": 8,
                "figure_5_colorbar": "0..7",
                "seurat_annotations": 10,
            },
            source="https://cpa-tools.readthedocs.io/en/latest/tutorials/Kang.html",
            author_commit="05e89071f6bae502eedfd3464fad4e8f75f506c1",
            nico_commit="00dd133323436f8fc636a250ec2d8ad512ad7247",
            roles={
                key: dict(
                    n=len(ix),
                    types=len(set(self.labels[ix])),
                    sha256=hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest(),
                )
                for key, ix in self.g.items()
            },
        )
        save_json(folder / "audit.json", result)
        return result
