"""Static local report. Every numeric comparison also has a CSV."""

from html import escape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from .data import LABELS, MODELS, atomic, csv

INK = "#173149"
COLORS = {
    "sfa": "#037d72",
    "latentfm": "#375aca",
    "vae": "#d87624",
    "pca": "#78579b",
    "real": "#485b6c",
}
NAMES = {"sfa": "SFA", "latentfm": "Latent FM", "vae": "VAE", "pca": "PCA", "real": "Real"}
CELLS = ["#176f69", "#395bd0", "#d44738", "#e39900", "#713f98", "#168bb9", "#804336", "#8b9b26"]
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 155,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c8d7dc",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "legend.frameon": False,
    }
)


def finish(root, name, fig, title, c):
    prefix = "SMOKE ONLY   /   " if c["smoke"] else ""
    fig.suptitle(prefix + title, fontsize=14, fontweight="bold", x=0.025, ha="left")
    fig.tight_layout(pad=1.6)
    with atomic(root / (name + ".png")) as tmp:
        fig.savefig(tmp, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def heat(ax, table, title, xangle=0):
    array = table.to_numpy()
    ax.imshow(np.sqrt(array), aspect="auto", cmap="Blues", vmin=0)
    ax.set_xticks(
        np.arange(len(table.columns)),
        table.columns,
        rotation=xangle,
        ha="right" if xangle else "center",
    )
    ax.set_yticks(np.arange(len(table)), table.index)
    ax.set_title(title, pad=12)
    for (r, col), v in np.ndenumerate(array):
        if v:
            ax.text(
                col,
                r,
                str(int(v)),
                ha="center",
                va="center",
                color="white" if v > 0.34 * array.max() else INK,
            )
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def audit_plots(root, d, c):
    o = d.obs
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7))
    n = o.cell_type.value_counts().sort_values()
    bars = left.barh(n.index, n, color=[CELLS[LABELS.index(label)] for label in n.index])
    left.set_xlim(0, n.max() * 1.23)
    left.bar_label(bars, padding=4, fmt="%d")
    left.set_title(f"Cell labels  /  n = {len(o):,}")
    left.set_xlabel("Cells")
    heat(right, pd.crosstab(o.cell_type, o.split_B)[["train", "valid", "ood"]], "Original split_B")
    finish(
        root,
        "01_audit/labels",
        fig,
        "01    Kang PBMC    /    The OOD partition contains B cells only",
        c,
    )
    fig, ax = plt.subplots(figsize=(10.7, 5.6))
    heat(
        ax,
        pd.crosstab(o.cell_type, o.seurat_annotations),
        "Rows: cell_type   ·   Columns: seurat_annotations",
        30,
    )
    finish(root, "01_audit/annotation_map", fig, "01    From ten annotations to eight labels", c)


def projection(root, d, c, kind, seed, z):
    import umap

    y, condition = d.labels[d.test], d.condition[d.test]
    coords = {
        "t-SNE": TSNE(
            perplexity=c["tsne_perplexity"],
            init="pca",
            learning_rate="auto",
            random_state=c["evaluation_seed"],
        ).fit_transform(z),
        "UMAP": umap.UMAP(n_jobs=1, random_state=c["evaluation_seed"]).fit_transform(z),
    }
    ref = kind if kind == "pca" else f"{kind}_{seed}"
    tab = dict(cell_id=d.ids[d.test], cell_type=y, condition=condition, seurat=d.fine[d.test])
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    for row, (name, xy) in enumerate(coords.items()):
        if not np.isfinite(xy).all():
            raise ValueError("Non-finite projection")
        tab[name + "_x"], tab[name + "_y"] = xy.T
        for col, (labels, values, colors) in enumerate(
            [(y, LABELS, CELLS), (condition, ["ctrl", "stimulated"], ["#35559e", "#da7022"])]
        ):
            ax = axes[row, col]
            for label, color in zip(values, colors):
                ix = labels == label
                ax.scatter(*xy[ix].T, s=12, alpha=0.8, color=color, lw=0, label=label)
            ax.set(xticks=[], yticks=[])
            ax.set_title(name + ("   /   Cell type" if col == 0 else "   /   Condition"))
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=1.5, fontsize=9)
    csv(root / "06_probes" / (ref + "_embedding.csv"), tab)
    tag = NAMES[kind] if seed == -1 else f"{NAMES[kind]}    /    seed {seed}"
    finish(
        root,
        "06_probes/" + ref + "_embedding",
        fig,
        "06    " + tag + "    /    Same coordinates, two labels",
        c,
    )


def study_plots(root, frames, c):
    km = pd.read_csv(root / "02_clusters/across_seeds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.25))
    for ax, metric in zip(axes, ["nmi", "ari"]):
        for kind in MODELS:
            m = km[km.model == kind].sort_values("k")
            ax.errorbar(
                m.k,
                m[metric + "_mean"],
                yerr=m[metric + "_std"].fillna(0),
                marker="o",
                label=NAMES[kind],
                color=COLORS[kind],
                capsize=3,
            )
        ax.set_xticks(c["cluster_counts"])
        ax.set(xlabel="K-Means clusters", ylabel=metric.upper())
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    finish(
        root,
        "02_clusters/k_sensitivity",
        fig,
        "02    Eight true labels    /    Mean over initializations, SD across training seeds",
        c,
    )
    assignments = frames["02_clusters/assignments"]
    for (kind, seed), part in assignments.groupby(["model", "seed"]):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        for ax, k in zip(axes, [7, 8]):
            m = part[part.k == k]
            tab = pd.crosstab(m.label, m.cluster).reindex(
                index=LABELS, columns=range(k), fill_value=0
            )
            heat(ax, tab, f"K = {k}")
        finish(
            root,
            f"02_clusters/{kind}_{seed}_counts",
            fig,
            f"02    {NAMES[kind]}    /    seed {seed}    /    Cell counts by cluster",
            c,
        )
    a = frames["03_annotations/scores"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric in zip(axes, ["nmi", "ari"]):
        tab = a.groupby(["annotation", "model"], sort=False)[metric].mean().unstack()
        tab[list(MODELS)].rename(
            columns=NAMES,
            index={
                "original_8": "Original 8",
                "seurat_10": "Seurat 10",
                "drop_T": "Exclude T",
                "T_to_CD4_T": "T + CD4 T",
                "T_to_CD8_T": "T + CD8 T",
            },
        ).plot.barh(ax=ax, color=[COLORS[k] for k in MODELS])
        ax.set(xlabel=metric.upper(), ylabel="")
        ax.get_legend().remove()
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.14), ncol=3, fontsize=9)
    finish(
        root,
        "03_annotations/labels",
        fig,
        "03    Alternative labels    /    Exploratory comparisons",
        c,
    )
    v = frames["04_splits/scores"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.55))
    for ax, metric in zip(axes, ["nmi", "ari"]):
        for j, kind in enumerate(MODELS):
            sub = v[(v.model == kind) & (v.k == 8) & (v.split == "resampled")]
            x = np.arange(len(c["seeds"])) + (j - 1) * 0.23
            bp = ax.boxplot(
                [sub[sub.seed == s][metric] for s in c["seeds"]],
                positions=x,
                widths=0.18,
                patch_artist=True,
                manage_ticks=False,
                medianprops={"color": INK},
                flierprops={"markersize": 3},
            )
            for b in bp["boxes"]:
                b.set_facecolor(COLORS[kind])
                b.set_alpha(0.8)
            ax.plot([], [], color=COLORS[kind], lw=6, label=NAMES[kind])
        ax.set_xticks(range(len(c["seeds"])), c["seeds"])
        ax.set(xlabel="Training seed", ylabel=metric.upper())
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.15), ncol=3, fontsize=9)
    finish(
        root,
        "04_splits/variability",
        fig,
        "04    Resampling the validation pool    /    K = 8, diagnostic only",
        c,
    )
    v = frames["05_vendi/scores"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for j, key in enumerate(["prior", "posterior_train"]):
        for i, col in enumerate(["vendi", "vendi_per_n"]):
            ax = axes[i, j]
            for kind in (*MODELS, "real"):
                part = v[(v.model == kind) & v.source.isin([key, "real_train"])]
                series = part.groupby("n")[col].mean()
                ax.plot(
                    series.index,
                    series.values,
                    marker="o",
                    ms=4,
                    color=COLORS[kind],
                    label=NAMES[kind],
                )
            ax.set(ylabel=["Vendi", "Vendi / N"][i], xlabel="Samples")
            if i == 0:
                ax.set_title(["Prior generation", "Posterior predictive · train"][j])
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(fontsize=8, loc="best")
    finish(
        root,
        "05_vendi/sizes",
        fig,
        "05    Cosine Vendi    /    Same reference size for every model",
        c,
    )
    p = frames["06_probes/scores"]
    all_rows = p[p.subset == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, target in zip(axes, ["cell_type", "condition"]):
        u = all_rows[all_rows.target == target].groupby("model")[["accuracy", "macro_f1"]].mean()
        u = u.reindex([*MODELS, "pca"]).rename(
            index=NAMES, columns={"accuracy": "Accuracy", "macro_f1": "Macro F1"}
        )
        u.plot.bar(ax=ax, color=["#186f74", "#91b9d1"], rot=0)
        ax.set(xlabel="", ylim=(0, 1.1))
        ax.set_title(target.replace("_", " ").capitalize())
        ax.legend(fontsize=9, loc="best")
    finish(
        root,
        "06_probes/linear",
        fig,
        "06    Linear probes    /    Fit on training cells, score on held-out cells",
        c,
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, stage in zip(axes.flat, ["sfa", "autoencoder", "flow", "vae"]):
        kind = stage if stage in ("sfa", "vae") else "latentfm"
        for i, seed in enumerate(c["seeds"]):
            t = pd.read_csv(root / "training_curves" / f"{kind}_{seed}_{stage}.csv")
            clr = ["#09786b", "#3e57bc", "#d77813"][i % 3]
            marker = "o" if len(t) < 2 else None
            ax.plot(t.epoch, t.train_loss, color=clr, ls="--", alpha=0.65, marker=marker)
            ax.plot(t.epoch, t.val_loss, color=clr, label=f"Seed {seed}", marker=marker)
        ax.set_title(stage.upper())
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    finish(
        root,
        "training_curves/loss",
        fig,
        "Loss    /    Dashed train, solid validation    /    Separate objective scales",
        c,
    )


def report(root, c):
    smoke = c["smoke"]
    style = """
    :root{color:#193348;background:#f2f6f7;font:16px/1.65 system-ui,-apple-system,sans-serif}
    body{margin:0 auto;max-width:1070px;padding:24px 4vw 70px}
    header{background:#113147;color:white;padding:28px 34px;border-radius:12px}
    header small{letter-spacing:.13em;color:#93e5d4}h1{font-size:30px;margin:6px 0}
    h2{margin:0 0 12px;font-size:22px}p{margin:8px 0 14px}
    section{margin:18px 0;background:white;padding:22px 28px;border:1px solid #dfe8eb;border-radius:12px}
    a{color:#006d6d;text-underline-offset:3px}img{max-width:100%;margin:12px auto;display:block}
    .scroll{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}
    td,th{padding:9px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #e6ecee}
    th{background:#e8f4f3;color:#234958}td:first-child,th:first-child{text-align:left}
    .files{font-size:13px;overflow-wrap:anywhere}summary{cursor:pointer;color:#006d6d}
    .warning{background:#fff3dc;color:#833900;padding:8px 12px;font-weight:bold}
    """
    mode = "Smoke test" if smoke else "Full evaluation"
    out = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Kang RNA · " + mode + "</title><style>" + style + "</style><body>",
        "<header><small>DD2610  /  KANG PBMC  /  " + mode + "</small>",
        "<h1>Do cell labels and evaluation choices change how the models rank?</h1>",
        f"<div>5,000 genes &middot; 32 latent dimensions &middot; Training seeds {', '.join(map(str, c['seeds']))} &middot; SFA, Latent FM and VAE</div></header>",
    ]
    if smoke:
        out.append(
            '<div class="warning">Smoke test only. Each training stage used two batches. Evaluation used subsets of the validation data. These scores verify the pipeline and cannot support conclusions about model performance.</div>'
        )

    headings = {
        "model": "Model",
        "seed": "Training seed",
        "k": "K",
        "n": "Draws",
        "nmi_mean": "Mean NMI",
        "nmi_std": "NMI SD",
        "ari_mean": "Mean ARI",
        "ari_std": "ARI SD",
        "vendi_mean": "Mean Vendi",
        "log_q_mean": "Mean log q",
        "nmi_8_minus_7_mean": "Mean NMI change",
        "nmi_8_minus_7_std": "NMI change SD",
        "ari_8_minus_7_mean": "Mean ARI change",
        "ari_8_minus_7_std": "ARI change SD",
        "nmi_delta": "Mean NMI difference",
        "ari_delta": "Mean ARI difference",
        "sfa_nmi_win_fraction": "SFA win rate (NMI)",
        "sfa_ari_win_fraction": "SFA win rate (ARI)",
        "target": "Prediction target",
        "accuracy_mean": "Mean accuracy",
        "macro_f1_mean": "Mean macro F1",
        "macro_f1_std": "Macro F1 SD",
    }

    def table(frame):
        frame = frame.copy()
        if "model" in frame:
            frame["model"] = frame["model"].replace(NAMES)
        if "target" in frame:
            frame["target"] = frame["target"].replace(
                {"cell_type": "Cell type", "condition": "Stimulation status"}
            )
        if "k" in frame:
            frame["k"] = frame["k"].astype(int)
        frame = frame.rename(columns=headings)
        out.append(
            '<div class="scroll">'
            + frame.to_html(index=False, border=0, na_rep="—", float_format=lambda x: f"{x:.4f}")
            + "</div>"
        )

    def figure(path):
        if not (root / path).is_file():
            raise FileNotFoundError(path)
        out.append(f'<img src="{path}" loading="lazy" alt="{escape(path)}">')

    def links(path):
        out.append(
            '<p class="files">'
            + " · ".join(
                f'<a href="{p.relative_to(root)}">{escape(p.name)}</a>'
                for p in sorted((root / path).glob("*"))
                if p.suffix in (".csv", ".json")
            )
            + "</p>"
        )

    main = pd.read_csv(root / "primary.csv")
    main["model"] = main.model.map(NAMES)
    out.append("<section><h2>Results on the fixed evaluation set</h2>")
    if not smoke:
        out.append(
            "<p>We reserved 500 cells for final evaluation and fixed the K-Means initialization seed at 42. Means and sample standard deviations (SD) summarize three independent training seeds. Section 04 examines variation from resampling cells.</p>"
        )
    out.append(
        "<p>We kept all eight reference labels and varied the number of clusters (K). Higher normalized mutual information (NMI) and adjusted Rand index (ARI) indicate closer agreement with the labels.</p><p>We used the same generated samples at both values of K. Vendi measures diversity across one output per cell. SFA and VAE produced posterior predictions, while Latent FM produced deterministic reconstructions. Mean log q is the average log density of posterior draws. It is undefined for the deterministic encoder.</p>"
    )
    table(
        main[
            ["model", "k", "nmi_mean", "nmi_std", "ari_mean", "ari_std", "vendi_mean", "log_q_mean"]
        ]
    )
    if not smoke:
        for metric in ["nmi", "ari"]:
            v = main.pivot(index="k", columns="model", values=metric + "_mean")
            diff = v["SFA"] - v["Latent FM"]
            out.append(
                f"<p>The mean {metric.upper()} difference (SFA minus Latent FM) was {diff[7]:+.4f} at K = 7 and {diff[8]:+.4f} at K = 8.</p>"
            )
    out.append(
        "<p>Table 4a reports NMI and ARI of 0.633 and 0.460 for SFA, 0.617 and 0.457 for Latent FM, and 0.412 and 0.257 for VAE. The authors did not identify the individual held-out cells, so we fixed our own split before training.</p>"
    )
    out.append(
        '<a href="primary.csv">Main results</a> &middot; <a href="manifest.json">Configuration and versions</a> &middot; <a href="training.csv">Training log</a> &middot; <a href="https://openreview.net/pdf?id=KYdfvF2SZN">Original paper</a></section>'
    )
    chapters = [
        (
            "01_audit",
            "01 &middot; Data and annotations",
            "The paper describes seven cell types, and the released configuration requests seven clusters. The CPA file contains eight labels. All 633 cells labeled T have the finer annotation T activated. The original out-of-distribution (OOD) split contains only stimulated B cells. The file lacks verified donor IDs, so we split cells individually.",
            ["labels", "annotation_map"],
        ),
        (
            "02_clusters",
            "02 &middot; Sensitivity to the number of clusters",
            "We averaged scores across K-Means initializations for each training seed. Error bars show the sample SD across training seeds when multiple runs are available. Cluster numbers are arbitrary identifiers.",
            ["k_sensitivity"],
        ),
        (
            "03_annotations",
            "03 &middot; Sensitivity to cell annotations",
            "We reused the latent representations to compare eight CPA labels, ten Seurat annotations, exclusion of the T group, and hypothetical mergers of T with CD4 T or CD8 T. Each scheme changes the task. Scores alone cannot establish which annotation is biologically correct.",
            ["labels"],
        ),
        (
            "04_splits",
            "04 &middot; Cell selection and model rankings",
            "All models used the same resampled cells on each draw. The pool includes cells used for checkpoint selection, so these comparisons are diagnostic. We omit NMI and ARI for the B-only split. A positive difference favors SFA over Latent FM. Win rates show how often SFA scored higher across paired draws.",
            ["variability"],
        ),
        (
            "05_vendi",
            "05 &middot; Sample diversity and distributional error",
            "Each comparison uses the first N samples from each fixed pool and an equal number of real training cells. With a unit-diagonal similarity kernel, the Vendi score cannot exceed N. The reported score of 737.7 would require more than 500 samples under this definition. The paper does not establish how many generated samples entered this calculation. The tables also report errors in gene means and standard deviations, the fraction of negative values, and sliced Wasserstein distance.",
            ["sizes"],
        ),
        (
            "06_probes",
            "06 &middot; Cell identity and stimulation status",
            "We fitted linear classifiers using only training cells, with posterior means, deterministic encodings or PCA coordinates as features. We also predicted stimulation status within each cell type. Blank entries indicate that a class was missing or an estimate was unavailable. Each pair of plots uses the same coordinates, colored by cell type on the left and stimulation status on the right.",
            ["linear"],
        ),
    ]
    for path, title, note, plots in chapters:
        out.append(f"<section><h2>{title}</h2><p>{note}</p>")
        for name in plots:
            figure(f"{path}/{name}.png")
        if path == "02_clusters":
            table(pd.read_csv(root / path / "k_change_summary.csv"))
            out.append(
                "<p>For each training seed, we paired the same latent vectors and K-Means seeds. The table shows scores at K = 8 minus scores at K = 7. Positive values indicate that the extra cluster improved agreement with the labels.</p>"
            )
        if path == "04_splits":
            table(pd.read_csv(root / path / "rank_stability.csv"))
        if path == "06_probes":
            p = pd.read_csv(root / path / "across_seeds.csv")
            table(
                p[p.subset == "all"][
                    ["model", "target", "accuracy_mean", "macro_f1_mean", "macro_f1_std"]
                ]
            )
        more = [p for p in sorted((root / path).glob("*.png")) if p.stem not in plots]
        if more:
            out.append("<details><summary>Show figures by model and training seed</summary>")
            for p in more:
                figure(str(p.relative_to(root)))
            out.append("</details>")
        links(path)
        out.append("</section>")
    out.append(
        "<section><h2>Training curves</h2><p>Each model uses a different loss and scale. Assess convergence within each panel.</p>"
    )
    if not smoke:
        out.append(
            f"<p>For every VAE seed, we used a learning rate of {c['lr']:g} through epoch "
            f"{c['vae_lr_after_epoch']} and {c['vae_late_lr']:g} thereafter. "
            "The SFA and Latent FM schedules were unchanged.</p>"
        )
        if (root / "recovery.json").is_file():
            out.append(
                "<p>We revised the VAE schedule after the original constant-rate run for seed 0 "
                "produced a non-finite training loss at epoch 68. We restored the model and "
                "optimizer from epoch 60 and repeated training from epoch 61. The curves and "
                "timings exclude discarded work. We retained the completed SFA and Latent FM "
                'runs for seed 0. See the <a href="recovery.json">recovery record</a>.</p>'
            )
    figure("training_curves/loss.png")
    links("training_curves")
    out.append("</section></body></html>")
    with atomic(root / "index.html") as tmp:
        tmp.write_text("\n".join(out), encoding="utf-8")
