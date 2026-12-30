"""Six prespecified checks. No fitting of model weights in this module."""

import warnings

import numpy as np
import pandas as pd
from evaluation_baselines import vendi_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import LABELS, csv


def clustering(z, labels, k, init):
    if len(set(labels)) < 2:
        raise ValueError("Never cluster a single reference class for NMI or ARI")
    assignments = KMeans(n_clusters=k, n_init="auto", random_state=init).fit_predict(z)
    return dict(
        n=len(z),
        n_labels=len(set(labels)),
        k=k,
        km_seed=init,
        occupied=len(np.unique(assignments)),
        nmi=normalized_mutual_info_score(labels, assignments),
        ari=adjusted_rand_score(labels, assignments),
    ), assignments


def annotation_options(labels, fine):
    # Seven-label cases are counterfactuals, never changes to training labels.
    keep = np.ones(len(labels), dtype=bool)
    yield "original_8", keep, labels, 8
    yield "seurat_10", keep, fine, 10
    m = labels != "T"
    yield "drop_T", m, labels[m], 7
    for target in ["CD4 T", "CD8 T"]:
        yield "T_to_" + target.replace(" ", "_"), keep, np.where(m, labels, target), 7


def cluster_studies(d, data, c):
    z = data["sample"][d.test]
    y = d.labels[d.test]
    zmean = data["mean"][d.test]
    krows, annotations, tables = [], [], []
    init = c["kmeans_first_seed"]
    for i in range(init, init + c["kmeans_repeats"]):
        for k in c["cluster_counts"]:
            scores, groups = clustering(z, y, k, i)
            krows.append(dict(representation="draw", **scores))
            if i == init and k in (7, 8):
                krows.append(dict(representation="mean", **clustering(zmean, y, k, i)[0]))
                tables.extend(
                    dict(row=int(r), cell_id=d.ids[r], label=label, k=k, cluster=int(group))
                    for r, label, group in zip(d.test, y, groups)
                )
        for name, mask, labels, k in annotation_options(y, d.fine[d.test]):
            if len(np.unique(labels)) != k:
                raise ValueError(f"Unexpected labels in {name}")
            scores, _ = clustering(z[mask], labels, k, i)
            annotations.append(dict(annotation=name, **scores))
    # Held-out T cells versus the training set only, no self-neighbors.
    finder = NearestNeighbors(n_neighbors=c["neighbors"]).fit(data["mean"][d.train])
    query = d.test[y == "T"]
    neighbors = finder.kneighbors(data["mean"][query], return_distance=False)
    labels = d.labels[d.train[neighbors]]
    counts = [
        dict(
            neighbor=label,
            n_query=len(query),
            n_edges=labels.size,
            edges=int((labels == label).sum()),
            fraction=float((labels == label).mean()),
            train_fraction=float((d.labels[d.train] == label).mean()),
        )
        for label in LABELS
    ]
    return krows, annotations, tables, counts


def vendi(x):
    v = float(vendi_score(x))
    if not np.isfinite(v) or v < 1 - 1e-5 or v > len(x) + 1e-4:
        raise ValueError(f"Invalid cosine Vendi {v} for n={len(x)}")
    return v


def sliced(features, directions):
    return np.sort(features @ directions, axis=0)


def quality(x, ref, proj):
    # All rows within a comparison have the same weight. SW1 uses fixed unit vectors.
    diff = np.abs(sliced(x, proj) - sliced(ref, proj))
    v = vendi(x)
    return dict(
        n=len(x),
        vendi=v,
        vendi_per_n=v / len(x),
        gene_mean_rmse=np.sqrt(np.mean((x.mean(0) - ref.mean(0)) ** 2)),
        gene_sd_rmse=np.sqrt(np.mean((x.std(0) - ref.std(0)) ** 2)),
        negative_fraction=(x < 0).mean(),
        sliced_w1=diff.mean(),
    )


def protocols(d, data, c):
    # Draw once per observation, then index that draw in every paired comparison.
    lookup = np.full(len(d.x), -1)
    lookup[data["eval_rows"]] = np.arange(len(data["eval_rows"]))
    groups = [("test", d.test), ("valid_all", d.pool), ("ood_B", d.g["ood"])]
    groups += [("resampled", ix) for ix in d.resamples]
    rows = []
    for j, (name, ix) in enumerate(groups):
        yp = d.labels[ix]
        pos = lookup[ix]
        if (pos < 0).any():
            raise ValueError("Missing paired observation")
        predicted = data["paired"][pos]
        vs = vendi(predicted)
        row = dict(
            split=name,
            draw=j - 3 if j >= 3 else -1,
            n=len(ix),
            n_labels=len(set(yp)),
            role="primary" if name == "test" else "diagnostic",
            vendi=vs,
            vendi_per_n=vs / len(ix),
            log_q=float(data["logq"][ix].mean()) if "logq" in data else None,
            predictive_rmse=float(np.sqrt(((predicted - d.x[ix]) ** 2).mean())),
            negative_fraction=(predicted < 0).mean(),
            B_count=int((yp == "B").sum()),
            stimulated=int((d.condition[ix] == "stimulated").sum()),
        )
        if "paired_decoder_mean" in data:
            row["vendi_decoder_mean"] = vendi(data["paired_decoder_mean"][pos])
        if len(set(yp)) == 1:
            rows.append(dict(**row, reason="single cell type; clustering not applicable"))
        else:
            for k in [7, 8]:
                metrics, _ = clustering(data["sample"][ix], yp, k, c["kmeans_first_seed"])
                rows.append(
                    dict(**row, **{a: b for a, b in metrics.items() if a not in row}, reason="")
                )
    return rows


def size_study(d, data, c):
    rng = np.random.default_rng(c["evaluation_seed"])
    proj = rng.standard_normal((d.x.shape[1], 32)).astype("float32")
    proj /= np.linalg.norm(proj, axis=0)
    ref = d.x[d.reference]
    sources = (
        {"real_train": ref}
        if data is None
        else {
            k: data[k]
            for k in [
                "prior",
                "posterior_train",
                "prior_decoder_mean",
                "posterior_train_decoder_mean",
            ]
            if k in data
        }
    )
    return [
        dict(source=source, **quality(x[:n], ref[:n], proj))
        for source, x in sources.items()
        for n in c["vendi_sizes"]
    ]


def linear_probes(d, z):
    results = []
    for target, label, subset in [
        ("cell_type", d.labels, "all"),
        ("condition", d.condition, "all"),
    ] + [("condition", d.condition, s) for s in LABELS]:

        def restrict(ix):
            return ix if subset == "all" else ix[d.labels[ix] == subset]

        train, test = restrict(d.train), restrict(d.test)
        yt, ye = label[train], label[test]
        row = dict(
            target=target,
            subset=subset,
            n_train=len(yt),
            n_test=len(ye),
            n_classes_train=len(set(yt)),
            n_classes_test=len(set(ye)),
        )
        if min(len(set(yt)), len(set(ye))) < 2 or not set(ye).issubset(set(yt)):
            results.append(dict(**row, status="not identifiable: missing class"))
            continue
        model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(z[train], yt)
        pred = model.predict(z[test])
        results.append(
            dict(
                **row,
                status="ok",
                accuracy=accuracy_score(ye, pred),
                macro_f1=f1_score(ye, pred, average="macro", zero_division=0),
                stimulated_f1=f1_score(ye, pred, pos_label="stimulated", zero_division=0)
                if target == "condition"
                else None,
            )
        )
    return results


def pca_baseline(d, c):
    pca = PCA(
        n_components=c["latent_dim"], svd_solver="randomized", random_state=c["evaluation_seed"]
    )
    pca.fit(d.x[d.train])
    z = np.full((len(d.x), c["latent_dim"]), np.nan)
    for ids in [d.train, d.test]:
        z[ids] = pca.transform(d.x[ids])
    return z


def aggregate(frame, keys, values):
    return (
        frame.groupby(keys, sort=False, dropna=False)[values]
        .agg(["mean", "std"])
        .pipe(lambda g: g.set_axis(["_".join(pair) for pair in g.columns], axis=1))
        .reset_index()
    )


def paired(frame, keys):
    # Align on every randomness source before taking model differences.
    a = frame[frame.model == "sfa"]
    b = frame[frame.model == "latentfm"]
    common = a.merge(b, on=keys, suffixes=("_sfa", "_lfm"), validate="one_to_one")
    if len(common) != len(a) or len(common) != len(b):
        raise ValueError("Inconsistent paired evaluations")
    gaps = common[keys].copy()
    for col in ["nmi", "ari"]:
        gaps["delta_" + col] = common[col + "_sfa"] - common[col + "_lfm"]
    return gaps


def summarize(root, records, c):
    frames = {name: pd.DataFrame(rows) for name, rows in records.items()}
    for name, p in frames.items():
        csv(root / (name + ".csv"), p)
    k = frames["02_clusters/scores"]
    by_seed = aggregate(k[k.representation == "draw"], ["model", "seed", "k"], ["nmi", "ari"])
    csv(root / "02_clusters/by_seed.csv", by_seed)
    overall = aggregate(
        by_seed.rename(columns={"nmi_mean": "nmi", "ari_mean": "ari"}),
        ["model", "k"],
        ["nmi", "ari"],
    )
    csv(root / "02_clusters/across_seeds.csv", overall)
    primary = k[
        (k.representation == "draw") & (k.km_seed == c["kmeans_first_seed"]) & k.k.isin([7, 8])
    ]
    csv(root / "02_clusters/release_initialization.csv", primary)
    by_k = k[k.representation == "draw"].pivot(
        index=["model", "seed", "km_seed"], columns="k", values=["nmi", "ari"]
    )
    change = pd.DataFrame(
        {metric + "_8_minus_7": by_k[(metric, 8)] - by_k[(metric, 7)] for metric in ["nmi", "ari"]}
    ).reset_index()
    csv(root / "02_clusters/k8_minus_k7.csv", change)
    csv(
        root / "02_clusters/k_change_summary.csv",
        aggregate(change, ["model", "seed"], ["nmi_8_minus_7", "ari_8_minus_7"]),
    )
    gaps = paired(k[k.representation == "draw"], ["seed", "k", "km_seed"])
    csv(root / "02_clusters/paired_deltas.csv", gaps)
    ann = aggregate(
        frames["03_annotations/scores"], ["model", "seed", "annotation"], ["nmi", "ari"]
    )
    csv(root / "03_annotations/by_seed.csv", ann)
    csv(
        root / "03_annotations/across_seeds.csv",
        aggregate(
            ann.rename(columns={"nmi_mean": "nmi", "ari_mean": "ari"}),
            ["model", "annotation"],
            ["nmi", "ari"],
        ),
    )
    splits = frames["04_splits/scores"]
    subset = splits[splits.split == "resampled"]
    csv(
        root / "04_splits/subset_variability.csv",
        aggregate(subset, ["model", "seed", "k"], ["nmi", "ari", "vendi"]),
    )
    delta = paired(subset, ["seed", "k", "draw"])
    csv(root / "04_splits/paired_deltas.csv", delta)
    csv(
        root / "04_splits/rank_stability.csv",
        delta.groupby(["seed", "k"])
        .agg(
            n=("draw", "size"),
            nmi_delta=("delta_nmi", "mean"),
            ari_delta=("delta_ari", "mean"),
            sfa_nmi_win_fraction=("delta_nmi", lambda v: (v > 0).mean()),
            sfa_ari_win_fraction=("delta_ari", lambda v: (v > 0).mean()),
        )
        .reset_index(),
    )
    csv(
        root / "05_vendi/across_seeds.csv",
        aggregate(
            frames["05_vendi/scores"],
            ["model", "source", "n"],
            [
                "vendi",
                "vendi_per_n",
                "gene_mean_rmse",
                "gene_sd_rmse",
                "negative_fraction",
                "sliced_w1",
            ],
        ),
    )
    csv(
        root / "06_probes/across_seeds.csv",
        aggregate(
            frames["06_probes/scores"],
            ["model", "target", "subset"],
            ["accuracy", "macro_f1", "stimulated_f1"],
        ),
    )
    core = aggregate(
        splits[splits.split == "test"], ["model", "k"], ["nmi", "ari", "vendi", "log_q"]
    )
    csv(root / "primary.csv", core)
    return frames
