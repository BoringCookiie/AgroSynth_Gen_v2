"""Generates all 6 publication-ready English figures (300 DPI) for the IEEE conference paper.

Outputs to ``paper/figures/`` without depending on pandas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments"
OUT_DIR = REPO_ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})

CLASS_NAMES = [
    "healthy",
    "early_blight",
    "late_blight",
    "septoria_leaf_spot",
    "tylcv",
]
CLASS_LABELS = ["Healthy", "Early Blight", "Late Blight", "Septoria", "TYLCV"]
CLASS_SHORT = ["Hea", "EB", "LB", "Sep", "TYL"]

CONDITIONS: list[tuple[str, str, str]] = [
    ("real_only", "Real Only", "#64748b"),
    ("real_classic_aug", "Real + Aug.", "#334155"),
    ("modelA_r1", "Model A (1:1)", "#2563eb"),
    ("modelA_r2", "Model A (2:1)", "#93c5fd"),
    ("modelA_plus_C_r1", "Model A+C (1:1)", "#0284c7"),
    ("modelA_plus_C_r2", "Model A+C (2:1)", "#7dd3fc"),
    ("modelB_r1", "Model B (1:1)", "#10b981"),
    ("modelB_r2", "Model B (2:1)", "#6ee7b7"),
    ("modelB_plus_C_r1", "Model B+C (1:1)", "#047857"),
    ("modelB_plus_C_r2", "Model B+C (2:1)", "#a7f3d0"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_evals() -> dict[str, dict[str, Any]]:
    return {
        key: json.loads((EXP_DIR / "eval" / key / "eval_summary.json").read_text(encoding="utf-8"))
        for key, _, _ in CONDITIONS
    }


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "#0f172a",
    lw: float = 1.4,
    fontsize_title: float = 9.0,
    fontsize_body: float = 7.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    if body:
        ax.text(
            x + w / 2,
            y + h - 0.030,
            title,
            ha="center",
            va="top",
            fontsize=fontsize_title,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + (h - 0.040) / 2,
            body,
            ha="center",
            va="center",
            fontsize=fontsize_body,
            color="#1e293b",
            linespacing=1.28,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize_title,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    ls: str = "-",
    lw: float = 1.4,
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.28,head_length=0.45",
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )


def plot_fig1_architecture() -> None:
    """Clear schematic diagram of the AgroSynth Gen architecture and leak-free protocol."""
    fig, ax = plt.subplots(figsize=(13.8, 5.8), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Background stage zones
    zones = [
        (0.01, 0.075, 0.175, 0.84, "#f8fafc", "#cbd5e1", "1. Leak-Free Splits"),
        (0.20, 0.075, 0.34, 0.84, "#eff6ff", "#93c5fd", "2. Conditional Generation (From Scratch)"),
        (0.555, 0.075, 0.185, 0.84, "#ecfdf5", "#6ee7b7", "3. Component C: Filter"),
        (0.755, 0.075, 0.235, 0.84, "#fefce8", "#fcd34d", "4. Decoupled Evaluation"),
    ]
    for zx, zy, zw, zh, zfc, zec, zlbl in zones:
        ax.add_patch(
            FancyBboxPatch(
                (zx, zy),
                zw,
                zh,
                boxstyle="round,pad=0.008,rounding_size=0.016",
                facecolor=zfc,
                edgecolor=zec,
                linewidth=1.2,
                linestyle="--",
                zorder=1,
            )
        )
        ax.text(zx + zw / 2, zy + zh - 0.022, zlbl, ha="center", va="top", fontsize=9.1, fontweight="bold", color="#0f172a", zorder=2)

    # Zone 1: Inputs & Splits
    _box(
        ax, 0.022, 0.56, 0.151, 0.26,
        r"Training Set ($\mathcal{D}_{\mathrm{train}}$)",
        "500 real leaves\n(100/class, 64x64)\nleaf-map + pHash\nUnion-Find grouped\nONLY training input",
        "#ffffff", "#475569",
    )
    _box(
        ax, 0.022, 0.32, 0.151, 0.19,
        r"Validation ($\mathcal{D}_{\mathrm{val}}$)",
        "240 imgs (48/cls, 12 gr)\nKID/FID selection &\nfilter calibration ONLY",
        "#f1f5f9", "#64748b",
    )
    _box(
        ax, 0.022, 0.095, 0.151, 0.18,
        "Held-Out Test Sets",
        "PV Test (772 / 190 gr)\nPlantDoc (1861 / 458 gr)\nNever seen in Stages 1-3",
        "#fef2f2", "#dc2626", title_color="#991b1b",
    )

    # Zone 2: Generator & Auxiliary Classifier
    _box(
        ax, 0.215, 0.57, 0.145, 0.25,
        "AuxResNet18 (C_aux)",
        "64x64 ResNet-18\nFrom scratch on\nD_train only\nval F1 = 0.9711\nFROZEN weights",
        "#dbeafe", "#1d4ed8", title_color="#1e3a8a",
    )
    _box(
        ax, 0.382, 0.57, 0.145, 0.25,
        "Generator G (EMA)",
        "z ~ N(0,I), c in {0..4}\n2-layer Mapping +\nStyleGAN2 Synthesis\n(fmaps=0.5, 64x64)\nBudget: 1000 kimg",
        "#ffffff", "#2563eb", title_color="#1e40af",
    )
    _box(
        ax, 0.382, 0.32, 0.145, 0.20,
        "Discriminator D + ADA",
        "ADA augpipe='bgc'\ntarget r_t = 0.6\nR1 gamma = 0.0256\nBest ckpt on D_val",
        "#ffffff", "#2563eb", title_color="#1e40af",
    )
    _box(
        ax, 0.215, 0.095, 0.312, 0.175,
        "Model A vs. Model B Objective",
        "Model A (Baseline): L_adv(G, D) + Path-Length Reg.  (best: 760 kimg)\n"
        "Model B (+C_aux): L_adv + lambda_aux * CE(C_aux(x_hat), c)\n"
        "                  (lambda_aux = 0.1, 100 kimg warmup, best: 840 kimg)",
        "#eff6ff", "#1d4ed8", title_color="#1e3a8a", fontsize_body=7.3,
    )

    # Zone 3: Component C Filtering
    _box(
        ax, 0.568, 0.48, 0.159, 0.34,
        "Val-Calibrated 3-Gate Filter",
        "Using frozen C_aux:\n"
        "1) Class conf.:\n   p(c|x_hat) >= 0.90\n"
        "2) Anti-memorization:\n   d_NN(D_train) >= 0.0030\n"
        "3) Anti-duplicate:\n   d_NN(syn) >= 0.0022",
        "#ffffff", "#059669", title_color="#065f46",
    )
    _box(
        ax, 0.568, 0.14, 0.159, 0.27,
        "Balanced Synthetic Pool",
        "5 classes, equal counts\nRatio 1:1 (500 imgs)\nRatio 2:1 (1000 imgs)\n0.0% pHash<=6 dupes\nagainst D_train",
        "#d1fae5", "#047857", title_color="#064e3b",
    )

    # Zone 4: Downstream Eval
    _box(
        ax, 0.770, 0.52, 0.205, 0.30,
        "EvalDenseNet121",
        "64x64 DenseNet-121\n(distinct family vs C_aux)\nFrom scratch, 3 seeds\n[42, 123, 456]\nFixed budget: 1600 steps\nInput: Real (500) + Syn",
        "#ffffff", "#b45309", title_color="#78350f",
    )
    _box(
        ax, 0.770, 0.11, 0.205, 0.33,
        "Held-Out Evaluation",
        "1) PlantVillage Test\n   (772 imgs / 190 groups)\n"
        "2) PlantDoc External\n   (1861 crops / 458 groups)\n"
        "3) PlantDoc TEST split\n"
        "Metric: Macro-F1 +\nGroup-Level 95% Bootstrap",
        "#fef3c7", "#d97706", title_color="#78350f",
    )

    # --- Clean non-overlapping connectors ---
    # 1. train_reduced -> AuxResNet18 & D
    _arrow(ax, 0.173, 0.695, 0.215, 0.695, color="#334155")
    ax.plot([0.173, 0.193, 0.193, 0.368], [0.60, 0.60, 0.42, 0.42], color="#334155", lw=1.3, zorder=4)
    _arrow(ax, 0.364, 0.42, 0.382, 0.42, color="#334155", lw=1.3)

    # 2. Real data top route -> EvalDenseNet121
    ax.plot([0.097, 0.097, 0.872, 0.872], [0.82, 0.955, 0.955, 0.83], color="#475569", lw=1.25, zorder=2)
    _arrow(ax, 0.872, 0.87, 0.872, 0.822, color="#475569", lw=1.25)
    ax.text(0.49, 0.963, r"Real training set ($\mathcal{D}_{\mathrm{train}}$: 500 imgs) combined at 1:1 or 2:1 ratio (no classic aug.)", ha="center", va="bottom", fontsize=7.8, color="#334155", style="italic")

    # 3. AuxResNet18 -> G (Model B loss)
    _arrow(ax, 0.360, 0.695, 0.382, 0.695, color="#1d4ed8", ls="--")
    ax.text(0.371, 0.718, "L_aux", ha="center", va="bottom", fontsize=7.0, color="#1d4ed8", fontweight="bold")

    # 4. AuxResNet18 -> Filter C routed cleanly in corridor y=0.848 (below zone titles at y=0.895)
    ax.plot([0.287, 0.287, 0.647, 0.647], [0.82, 0.855, 0.855, 0.826], color="#1d4ed8", lw=1.2, ls=":", zorder=4)
    _arrow(ax, 0.647, 0.845, 0.647, 0.822, color="#1d4ed8", lw=1.2, ls=":")
    ax.text(0.467, 0.858, "Frozen C_aux features & softmax", ha="center", va="bottom", fontsize=7.2, color="#1d4ed8", fontweight="bold")

    # 5. G -> D and G -> Filter C
    _arrow(ax, 0.454, 0.57, 0.454, 0.522, color="#2563eb")
    _arrow(ax, 0.527, 0.695, 0.568, 0.695, color="#059669")

    # 6. val.csv -> Filter C routed cleanly in corridor y=0.295 (below D, above Objective box)
    ax.plot([0.173, 0.193, 0.193, 0.546, 0.546], [0.38, 0.38, 0.295, 0.295, 0.56], color="#64748b", lw=1.2, ls=":", zorder=4)
    _arrow(ax, 0.546, 0.56, 0.568, 0.56, color="#64748b", lw=1.2, ls=":")
    ax.text(0.285, 0.298, r"$\mathcal{D}_{\mathrm{val}}$ threshold calibration (no test access)", ha="center", va="bottom", fontsize=6.8, color="#475569", style="italic")

    # 7. Filter C -> Balanced Pool -> EvalDenseNet121 -> Held-Out Evaluation
    _arrow(ax, 0.647, 0.48, 0.647, 0.412, color="#059669")
    ax.plot([0.727, 0.745, 0.745], [0.275, 0.275, 0.67], color="#b45309", lw=1.35, zorder=4)
    _arrow(ax, 0.745, 0.67, 0.770, 0.67, color="#b45309", lw=1.35)
    _arrow(ax, 0.872, 0.52, 0.872, 0.442, color="#d97706")

    # 8. Sanctuarized Tests -> Held-Out Evaluation routed cleanly below all zones at y=0.045
    ax.plot([0.097, 0.097, 0.872, 0.872], [0.095, 0.045, 0.045, 0.105], color="#dc2626", lw=1.3, ls="--", zorder=4)
    _arrow(ax, 0.872, 0.07, 0.872, 0.108, color="#dc2626", lw=1.3, ls="--")
    ax.text(0.49, 0.012, "Strict anti-leakage barrier: held-out PlantVillage Test & PlantDoc External accessed ONCE at Stage 4", ha="center", va="bottom", fontsize=7.8, color="#991b1b", fontweight="bold")

    plt.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_training_dynamics() -> None:
    a_val = load_jsonl(EXP_DIR / "modelA_baseline" / "val_metrics.jsonl")
    b_val = load_jsonl(EXP_DIR / "modelB_aux_cls" / "val_metrics.jsonl")
    a_k = [r["kimg"] for r in a_val]
    b_k = [r["kimg"] for r in b_val]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=300)

    ax = axes[0, 0]
    a_kid = [r["val_kid_mean"] for r in a_val]
    b_kid = [r["val_kid_mean"] for r in b_val]
    ax.plot(a_k, a_kid, "-o", ms=3.2, color="#2563eb", label="Model A (Baseline, best: 760 kimg)")
    ax.plot(b_k, b_kid, "-s", ms=3.2, color="#059669", label="Model B (+AuxResNet18, best: 840 kimg)")
    ax.axvline(760, color="#2563eb", ls="--", alpha=0.4)
    ax.axvline(840, color="#059669", ls="--", alpha=0.4)
    ax.scatter([760], [min(a_kid)], color="#1d4ed8", s=55, zorder=5)
    ax.scatter([840], [min(b_kid)], color="#047857", s=55, zorder=5)
    ax.set_title(r"(a) Validation KID on $\mathcal{D}_{\mathrm{val}}$ (lower is better)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Training progress (kimg)")
    ax.set_ylabel("KID")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3)

    ax = axes[0, 1]
    ax.plot(a_k, [r["val_fid"] for r in a_val], "-o", ms=3.2, color="#2563eb", label="Model A (best 760: 98.52)")
    ax.plot(b_k, [r["val_fid"] for r in b_val], "-s", ms=3.2, color="#059669", label="Model B (best 840: 85.82)")
    ax.axvline(760, color="#2563eb", ls="--", alpha=0.4)
    ax.axvline(840, color="#059669", ls="--", alpha=0.4)
    ax.set_title(r"(b) Validation FID on $\mathcal{D}_{\mathrm{val}}$ (lower is better)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Training progress (kimg)")
    ax.set_ylabel("FID")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3)

    ax = axes[1, 0]
    ax.plot(a_k, [r["ada_p"] for r in a_val], "-o", ms=3.2, color="#2563eb", label="Model A")
    ax.plot(b_k, [r["ada_p"] for r in b_val], "-s", ms=3.2, color="#059669", label="Model B")
    ax.axhline(0.85, color="#dc2626", ls=":", lw=1.3, label="ADA saturation threshold (0.85)")
    ax.set_title("(c) Adaptive Discriminator Augmentation p (r_t = 0.6)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Training progress (kimg)")
    ax.set_ylabel("Augmentation probability p")
    ax.set_ylim(0, 0.92)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3)

    ax = axes[1, 1]
    ax.plot(a_k, [r["intra_class_cos_dist_mean"] for r in a_val], "-o", ms=3.0, color="#2563eb", label="Intra-class div. (A)")
    ax.plot(b_k, [r["intra_class_cos_dist_mean"] for r in b_val], "-s", ms=3.0, color="#059669", label="Intra-class div. (B)")
    ax.plot(a_k, [r["nn_train_cos_dist_mean"] for r in a_val], "--", color="#2563eb", alpha=0.65, label="NN dist. to train (A)")
    ax.plot(b_k, [r["nn_train_cos_dist_mean"] for r in b_val], "--", color="#059669", alpha=0.65, label="NN dist. to train (B)")
    ax.set_title(r"(d) Intra-Class Diversity & NN Distance to $\mathcal{D}_{\mathrm{train}}$", fontsize=10, fontweight="bold")
    ax.set_xlabel("Training progress (kimg)")
    ax.set_ylabel("Inception cosine distance")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, ncol=2)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_training_dynamics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_visual_samples() -> None:
    sources = [
        (r"Real ($\mathcal{D}_{\mathrm{train}}$)", REPO_ROOT / "data" / "processed" / "stylegan2ada_train_reduced_64_v2"),
        ("Model A (760 kimg)", EXP_DIR / "modelA_baseline" / "samples_best760_100perclass"),
        ("Model A+C (Filtered)", EXP_DIR / "modelA_plus_C" / "samples_best760_100perclass"),
        ("Model B (840 kimg)", EXP_DIR / "modelB_aux_cls" / "samples_best840_100perclass"),
        ("Model B+C (Filtered)", EXP_DIR / "modelB_plus_C" / "samples_best840_100perclass"),
    ]
    pick_indices = [0, 35, 70]

    fig, axes = plt.subplots(len(CLASS_NAMES), len(sources), figsize=(12.6, 6.6), dpi=300)
    for col_idx, (src_title, src_dir) in enumerate(sources):
        ds = json.loads((src_dir / "dataset.json").read_text(encoding="utf-8"))["labels"]
        by_cls: dict[int, list[Path]] = {i: [] for i in range(5)}
        for rel, cid in ds:
            by_cls[int(cid)].append(src_dir / rel)

        for row_idx, cls_label in enumerate(CLASS_LABELS):
            ax = axes[row_idx, col_idx]
            picks = [by_cls[row_idx][min(idx, len(by_cls[row_idx]) - 1)] for idx in pick_indices]
            strip = Image.new("RGB", (64 * 3 + 4, 64), color=(245, 245, 245))
            for k, img_path in enumerate(picks):
                with Image.open(img_path) as im:
                    strip.paste(im.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS), (k * 66, 0))
            ax.imshow(strip)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(src_title, fontsize=9.8, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(cls_label, fontsize=9.2, fontweight="bold")

    plt.tight_layout(h_pad=0.35, w_pad=0.4)
    fig.savefig(OUT_DIR / "fig3_visual_samples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_downstream_benchmark(evals: dict[str, dict[str, Any]]) -> None:
    labels = [lbl for _, lbl, _ in CONDITIONS]
    colors = [c for _, _, c in CONDITIONS]
    x = np.arange(len(CONDITIONS))

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.6), dpi=300, sharex=True)
    panels = [
        ("plantvillage_test", "(a) PlantVillage Held-Out Test (772 imgs / 190 groups) — Macro-F1", (0.915, 0.988)),
        ("plantdoc_external", "(b) PlantDoc External Field Benchmark (1,861 crops / 458 groups) — Macro-F1", (0.165, 0.315)),
        ("plantdoc_test_only", "(c) PlantDoc Official TEST Split (110 crops / 42 imgs) — Macro-F1", (0.09, 0.425)),
    ]

    for ax, (split_key, title, ylim) in zip(axes, panels):
        means = [evals[k]["aggregate"][split_key]["f1_macro_mean"] for k, _, _ in CONDITIONS]
        stds = [evals[k]["aggregate"][split_key]["f1_macro_std"] for k, _, _ in CONDITIONS]
        ci_lo = [evals[k]["aggregate"][split_key]["bootstrap_ci95_low_mean"] for k, _, _ in CONDITIONS]
        ci_hi = [evals[k]["aggregate"][split_key]["bootstrap_ci95_high_mean"] for k, _, _ in CONDITIONS]

        bars = ax.bar(x, means, width=0.66, color=colors, edgecolor="#0f172a", lw=0.6, alpha=0.92, zorder=3)
        ax.errorbar(
            x, means,
            yerr=[np.array(means) - np.array(ci_lo), np.array(ci_hi) - np.array(means)],
            fmt="none", ecolor="#64748b", elinewidth=1.0, capsize=3, alpha=0.6, zorder=4,
            label="95% group-bootstrap CI",
        )
        ax.errorbar(
            x, means, yerr=stds, fmt="none", ecolor="#0f172a", elinewidth=1.7, capsize=4, zorder=5,
            label="3-seed std. dev.",
        )
        ax.axhline(means[0], color="#64748b", ls="--", lw=1.0, alpha=0.8, zorder=2)
        ax.axhline(means[1], color="#1e293b", ls=":", lw=1.0, alpha=0.8, zorder=2)

        best_idx = int(np.argmax(means))
        for i, (bar, m, s) in enumerate(zip(bars, means, stds)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + s + (ylim[1] - ylim[0]) * 0.018,
                f"{m:.4f}",
                ha="center", va="bottom", fontsize=8.1,
                fontweight="bold" if i == best_idx else "normal",
                color="#047857" if i == best_idx else "#0f172a",
            )
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.25, zorder=0)
        if split_key == "plantvillage_test":
            ax.legend(loc="lower right", fontsize=8.5)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=22, ha="right", fontsize=9.0)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_downstream_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_per_class_f1(evals: dict[str, dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)
    row_labels = [lbl for _, lbl, _ in CONDITIONS]
    for ax, split_key, title, vmin, vmax in [
        (axes[0], "plantvillage_test", "(a) PlantVillage Test (Internal)", 0.89, 1.00),
        (axes[1], "plantdoc_external", "(b) PlantDoc External (Field Shift)", 0.00, 0.60),
    ]:
        mat = np.zeros((len(CONDITIONS), len(CLASS_NAMES)), dtype=np.float64)
        for i, (k, _, _) in enumerate(CONDITIONS):
            for j, cls in enumerate(CLASS_NAMES):
                mat[i, j] = np.mean([s[split_key]["per_class"][cls]["f1"] for s in evals[k]["per_seed"]])
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_LABELS, rotation=18, ha="right", fontsize=8.8)
        ax.set_yticks(np.arange(len(CONDITIONS)))
        ax.set_yticklabels(row_labels, fontsize=8.6)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        mid = (vmin + vmax) / 2.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                col = "white" if val > mid + 0.12 * (vmax - vmin) else "#0f172a"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.0, color=col)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="F1")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_per_class_f1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_confusion_matrices(evals: dict[str, dict[str, Any]]) -> None:
    selected = [
        ("real_only", "Real Only"),
        ("real_classic_aug", "Real + Aug."),
        ("modelA_plus_C_r1", "Model A+C (1:1)"),
        ("modelB_plus_C_r1", "Model B+C (1:1)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), dpi=300)
    for row_idx, (split_key, row_label) in enumerate([("plantvillage_test", "PlantVillage Test"), ("plantdoc_external", "PlantDoc External")]):
        for col_idx, (cond_key, cond_title) in enumerate(selected):
            ax = axes[row_idx, col_idx]
            cms = [np.asarray(s[split_key]["confusion_matrix"], dtype=np.float64) for s in evals[cond_key]["per_seed"]]
            cm_mean = np.mean(cms, axis=0)
            cm_norm = np.divide(cm_mean, np.maximum(cm_mean.sum(axis=1, keepdims=True), 1e-9))
            ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            f1_val = evals[cond_key]["aggregate"][split_key]["f1_macro_mean"]
            ax.set_title(f"{cond_title}\n(F1 = {f1_val:.4f})", fontsize=9.2, fontweight="bold")
            ax.set_xticks(range(5))
            ax.set_xticklabels(CLASS_SHORT, fontsize=8.3)
            ax.set_yticks(range(5))
            ax.set_yticklabels(CLASS_SHORT if col_idx == 0 else [], fontsize=8.3)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\nTrue Class", fontsize=8.8, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Predicted Class", fontsize=8.3)
            for r in range(5):
                for c in range(5):
                    v = cm_norm[r, c]
                    ax.text(c, r, f"{v*100:.0f}", ha="center", va="center", fontsize=7.8, color="white" if v > 0.55 else "#0f172a")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig6_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evals = load_evals()
    plot_fig1_architecture()
    plot_fig2_training_dynamics()
    plot_fig3_visual_samples()
    plot_fig4_downstream_benchmark(evals)
    plot_fig5_per_class_f1(evals)
    plot_fig6_confusion_matrices(evals)
    print("Generated 6 English IEEE figures in:", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
