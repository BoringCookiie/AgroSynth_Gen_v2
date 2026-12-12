"""Génère les figures de synthèse Phase 3, le récapitulatif JSON et les archives livrables Modèle B / B+C.

Ne dépend pas de pandas (compatible Windows Smart App Control).
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments"
FIG_DIR = REPO_ROOT / "reports" / "phase3_figures"

CLASS_NAMES = [
    "healthy",
    "early_blight",
    "late_blight",
    "septoria_leaf_spot",
    "tylcv",
]
CLASS_LABELS_SHORT = ["Healthy", "Early blight", "Late blight", "Septoria", "TYLCV"]

CONDITIONS: list[tuple[str, str, str]] = [
    ("real_only", "Réel seul", "#64748b"),
    ("real_classic_aug", "Réel + Aug. cl.", "#334155"),
    ("modelA_r1", "Modèle A (1:1)", "#3b82f6"),
    ("modelA_r2", "Modèle A (2:1)", "#93c5fd"),
    ("modelA_plus_C_r1", "Modèle A+C (1:1)", "#0ea5e9"),
    ("modelA_plus_C_r2", "Modèle A+C (2:1)", "#7dd3fc"),
    ("modelB_r1", "Modèle B (1:1)", "#10b981"),
    ("modelB_r2", "Modèle B (2:1)", "#6ee7b7"),
    ("modelB_plus_C_r1", "Modèle B+C (1:1)", "#059669"),
    ("modelB_plus_C_r2", "Modèle B+C (2:1)", "#a7f3d0"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_eval_summaries() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, _, _ in CONDITIONS:
        p = EXP_DIR / "eval" / key / "eval_summary.json"
        out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out


def plot_fig1_generator_curves() -> None:
    """Courbes d'entraînement Modèle A vs Modèle B sur val.csv (0 -> 1000 kimg)."""
    a_val = load_jsonl(EXP_DIR / "modelA_baseline" / "val_metrics.jsonl")
    b_val = load_jsonl(EXP_DIR / "modelB_aux_cls" / "val_metrics.jsonl")

    a_k = [r["kimg"] for r in a_val]
    b_k = [r["kimg"] for r in b_val]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180)
    fig.suptitle(
        "Dynamique d'entraînement StyleGAN2-ADA (from scratch, 500 img réelles, 64×64) : Modèle A vs Modèle B",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # 1. val_KID
    ax = axes[0, 0]
    a_kid = [r["val_kid_mean"] for r in a_val]
    b_kid = [r["val_kid_mean"] for r in b_val]
    ax.plot(a_k, a_kid, "-o", markersize=3.5, color="#2563eb", label="Modèle A (baseline, best=760 kimg)")
    ax.plot(b_k, b_kid, "-s", markersize=3.5, color="#059669", label="Modèle B (+AuxResNet18, best=840 kimg)")
    ax.axvline(760, color="#2563eb", linestyle="--", alpha=0.45)
    ax.axvline(840, color="#059669", linestyle="--", alpha=0.45)
    ax.scatter([760], [min(a_kid)], color="#1d4ed8", s=60, zorder=5)
    ax.scatter([840], [min(b_kid)], color="#047857", s=60, zorder=5)
    ax.set_title("Validation KID (↓ meilleur, sur val.csv)")
    ax.set_xlabel("kimg")
    ax.set_ylabel("KID")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # 2. val_FID
    ax = axes[0, 1]
    a_fid = [r["val_fid"] for r in a_val]
    b_fid = [r["val_fid"] for r in b_val]
    ax.plot(a_k, a_fid, "-o", markersize=3.5, color="#2563eb", label="Modèle A (best 760: 98,5)")
    ax.plot(b_k, b_fid, "-s", markersize=3.5, color="#059669", label="Modèle B (best 840: 85,8)")
    ax.axvline(760, color="#2563eb", linestyle="--", alpha=0.45)
    ax.axvline(840, color="#059669", linestyle="--", alpha=0.45)
    ax.set_title("Validation FID (↓ meilleur, sur val.csv)")
    ax.set_xlabel("kimg")
    ax.set_ylabel("FID")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # 3. ADA p
    ax = axes[1, 0]
    ax.plot(a_k, [r["ada_p"] for r in a_val], "-o", markersize=3.5, color="#2563eb", label="Modèle A")
    ax.plot(b_k, [r["ada_p"] for r in b_val], "-s", markersize=3.5, color="#059669", label="Modèle B")
    ax.axhline(0.85, color="#dc2626", linestyle=":", linewidth=1.3, label="Seuil saturation ADA (0,85)")
    ax.set_title("Probabilité adaptative ADA p (cible r_t = 0,6)")
    ax.set_xlabel("kimg")
    ax.set_ylabel("ada_p")
    ax.set_ylim(0, 0.92)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # 4. Intra-class diversity & NN distance to train_reduced
    ax = axes[1, 1]
    ax.plot(a_k, [r["intra_class_cos_dist_mean"] for r in a_val], "-o", markersize=3.5, color="#2563eb", label="Diversité intra-classe A")
    ax.plot(b_k, [r["intra_class_cos_dist_mean"] for r in b_val], "-s", markersize=3.5, color="#059669", label="Diversité intra-classe B")
    ax.plot(a_k, [r["nn_train_cos_dist_mean"] for r in a_val], "--", color="#2563eb", alpha=0.65, label="Dist. NN train_reduced A")
    ax.plot(b_k, [r["nn_train_cos_dist_mean"] for r in b_val], "--", color="#059669", alpha=0.65, label="Dist. NN train_reduced B")
    ax.set_title("Diversité intra-classe & distance NN à train_reduced (↑)")
    ax.set_xlabel("kimg")
    ax.set_ylabel("Distance cosinus Inception")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig1_generator_training_curves.png", dpi=180)
    plt.close(fig)


def plot_fig2_downstream_comparison(evals: dict[str, dict[str, Any]]) -> None:
    """Barres comparatives des 10 conditions sur PV test, PlantDoc externe et PlantDoc TEST."""
    labels = [lbl for _, lbl, _ in CONDITIONS]
    colors = [c for _, _, c in CONDITIONS]
    x = np.arange(len(CONDITIONS))

    fig, axes = plt.subplots(3, 1, figsize=(13, 11.5), dpi=180, sharex=True)
    fig.suptitle(
        "Évaluation applicative EvalDenseNet121 (from scratch, 3 graines, budget fixe 1 600 pas) — 10 conditions",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    panels = [
        ("plantvillage_test", "PlantVillage Test interne (772 img / 190 groupes) — F1 macro", (0.91, 0.99)),
        ("plantdoc_external", "PlantDoc Externe terrain complet (1 861 crops / 458 groupes) — F1 macro", (0.16, 0.32)),
        ("plantdoc_test_only", "PlantDoc split TEST officiel (110 crops / 42 img) — F1 macro", (0.09, 0.43)),
    ]

    for ax, (split_key, title, ylim) in zip(axes, panels):
        means = [evals[k]["aggregate"][split_key]["f1_macro_mean"] for k, _, _ in CONDITIONS]
        stds = [evals[k]["aggregate"][split_key]["f1_macro_std"] for k, _, _ in CONDITIONS]
        ci_lo = [evals[k]["aggregate"][split_key]["bootstrap_ci95_low_mean"] for k, _, _ in CONDITIONS]
        ci_hi = [evals[k]["aggregate"][split_key]["bootstrap_ci95_high_mean"] for k, _, _ in CONDITIONS]

        bars = ax.bar(x, means, width=0.68, color=colors, edgecolor="#0f172a", linewidth=0.6, alpha=0.92, zorder=3)
        # Bootstrap 95% CI as light thin whiskers, seed std as darker caps
        ax.errorbar(
            x,
            means,
            yerr=[np.array(means) - np.array(ci_lo), np.array(ci_hi) - np.array(means)],
            fmt="none",
            ecolor="#475569",
            elinewidth=1.0,
            capsize=3,
            alpha=0.55,
            zorder=4,
            label="IC 95 % bootstrap (group_id)",
        )
        ax.errorbar(
            x,
            means,
            yerr=stds,
            fmt="none",
            ecolor="#0f172a",
            elinewidth=1.8,
            capsize=4,
            zorder=5,
            label="Écart-type (3 graines)",
        )

        # Reference lines for baselines
        ax.axhline(means[0], color="#64748b", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
        ax.axhline(means[1], color="#1e293b", linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)

        best_idx = int(np.argmax(means))
        for i, (bar, m, s) in enumerate(zip(bars, means, stds)):
            weight = "bold" if i == best_idx else "normal"
            col = "#047857" if i == best_idx else "#0f172a"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + s + (ylim[1] - ylim[0]) * 0.015,
                f"{m:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight=weight,
                color=col,
            )

        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_ylabel("F1 macro")
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.25, zorder=0)
        if split_key == "plantvillage_test":
            ax.legend(loc="lower right", fontsize=8.5)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=24, ha="right", fontsize=9.2)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(FIG_DIR / "fig2_downstream_comparison.png", dpi=180)
    plt.close(fig)


def plot_fig3_ablation_and_per_class(evals: dict[str, dict[str, Any]]) -> None:
    """Heatmap F1 par classe (PV test + PlantDoc externe) et deltas d'ablation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=180)
    fig.suptitle(
        "Analyse par classe (F1 moyen sur 3 graines) — Interne (PlantVillage) vs Externe (PlantDoc)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    row_labels = [lbl for _, lbl, _ in CONDITIONS]
    for ax, split_key, title, vmin, vmax in [
        (axes[0], "plantvillage_test", "PlantVillage Test interne", 0.89, 1.00),
        (axes[1], "plantdoc_external", "PlantDoc Externe (458 groupes)", 0.00, 0.60),
    ]:
        mat = np.zeros((len(CONDITIONS), len(CLASS_NAMES)), dtype=np.float64)
        for i, (k, _, _) in enumerate(CONDITIONS):
            for j, cls in enumerate(CLASS_NAMES):
                mat[i, j] = np.mean([s[split_key]["per_class"][cls]["f1"] for s in evals[k]["per_seed"]])

        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_LABELS_SHORT, rotation=20, ha="right", fontsize=9.5)
        ax.set_yticks(np.arange(len(CONDITIONS)))
        ax.set_yticklabels(row_labels, fontsize=9.0)
        ax.set_title(title, fontsize=11, fontweight="bold")

        mid = (vmin + vmax) / 2.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if val > mid + 0.12 * (vmax - vmin) else "#0f172a"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.3, color=txt_color, fontweight="medium")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="F1")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_ablation_per_class.png", dpi=180)
    plt.close(fig)


def plot_fig4_confusion_matrices(evals: dict[str, dict[str, Any]]) -> None:
    """Matrices de confusion normalisées par ligne (moyenne 3 graines) des 4 conditions clés."""
    selected = [
        ("real_only", "Réel seul"),
        ("real_classic_aug", "Réel + Aug. cl."),
        ("modelA_plus_C_r1", "Modèle A+C (1:1)"),
        ("modelB_plus_C_r1", "Modèle B+C (1:1)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), dpi=180)
    fig.suptitle(
        "Matrices de confusion normalisées par classe réelle (moyenne 3 graines) : PV Test (haut) vs PlantDoc Externe (bas)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    short = ["Hea", "EB", "LB", "Sep", "TYL"]
    for row_idx, (split_key, row_label) in enumerate([("plantvillage_test", "PlantVillage Test"), ("plantdoc_external", "PlantDoc Externe")]):
        for col_idx, (cond_key, cond_title) in enumerate(selected):
            ax = axes[row_idx, col_idx]
            cms = [np.asarray(s[split_key]["confusion_matrix"], dtype=np.float64) for s in evals[cond_key]["per_seed"]]
            cm_mean = np.mean(cms, axis=0)
            row_sums = cm_mean.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm_mean, np.maximum(row_sums, 1e-9))

            ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            f1_val = evals[cond_key]["aggregate"][split_key]["f1_macro_mean"]
            ax.set_title(f"{cond_title}\n(F1={f1_val:.4f})", fontsize=9.5, fontweight="bold")
            ax.set_xticks(range(5))
            ax.set_xticklabels(short, fontsize=8.5)
            ax.set_yticks(range(5))
            ax.set_yticklabels(short if col_idx == 0 else [], fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\nVraie classe", fontsize=9.0, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Classe prédite", fontsize=8.5)

            for r in range(5):
                for c in range(5):
                    v = cm_norm[r, c]
                    ax.text(
                        c,
                        r,
                        f"{v*100:.0f}",
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        color="white" if v > 0.55 else "#0f172a",
                    )

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(FIG_DIR / "fig4_confusion_matrices.png", dpi=180)
    plt.close(fig)


def plot_fig5_visual_plate() -> None:
    """Planche visuelle comparative : Réel (train_reduced) vs A vs A+C vs B vs B+C (5 classes × 4 exemples)."""
    sources = [
        ("Réel (train_reduced)", REPO_ROOT / "data" / "processed" / "stylegan2ada_train_reduced_64_v2"),
        ("Modèle A (760 kimg)", EXP_DIR / "modelA_baseline" / "samples_best760_100perclass"),
        ("Modèle A + C (filtré)", EXP_DIR / "modelA_plus_C" / "samples_best760_100perclass"),
        ("Modèle B (840 kimg)", EXP_DIR / "modelB_aux_cls" / "samples_best840_100perclass"),
        ("Modèle B + C (filtré)", EXP_DIR / "modelB_plus_C" / "samples_best840_100perclass"),
    ]
    n_examples = 3

    fig, axes = plt.subplots(len(CLASS_NAMES), len(sources), figsize=(14.5, 7.8), dpi=180)
    fig.suptitle(
        "Comparaison visuelle par classe (64×64 px) : Réel vs Modèle A, A+C, Modèle B et B+C",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    for col_idx, (src_title, src_dir) in enumerate(sources):
        ds = json.loads((src_dir / "dataset.json").read_text(encoding="utf-8"))["labels"]
        by_cls: dict[int, list[Path]] = {i: [] for i in range(5)}
        for rel, cid in ds:
            by_cls[int(cid)].append(src_dir / rel)

        for row_idx, cls_label in enumerate(CLASS_LABELS_SHORT):
            ax = axes[row_idx, col_idx]
            picks = by_cls[row_idx][:n_examples]
            strip = Image.new("RGB", (64 * n_examples + 2 * (n_examples - 1), 64), color=(240, 240, 240))
            for k, img_path in enumerate(picks):
                with Image.open(img_path) as im:
                    strip.paste(im.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS), (k * 66, 0))
            ax.imshow(strip)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(src_title, fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(cls_label, fontsize=9.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig5_visual_comparison_AB_C.png", dpi=180)
    plt.close(fig)


def zip_directory(src_dir: Path, dst_zip: Path) -> None:
    if dst_zip.exists():
        dst_zip.unlink()
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(src_dir))


def package_model_b_deliverables() -> None:
    """Crée deliverables/modelB/ au même format que deliverables/modelA/."""
    deliv_b = REPO_ROOT / "deliverables" / "modelB"
    deliv_b.mkdir(parents=True, exist_ok=True)

    # Exporte uniquement G_ema (+ training_set_kwargs) pour rester sous 100 Mo (format identique à deliverables/modelA)
    sg_dir = str(REPO_ROOT / "src" / "models" / "stylegan2ada")
    if sg_dir not in sys.path:
        sys.path.insert(0, sg_dir)
    with open(EXP_DIR / "modelB_aux_cls" / "checkpoints" / "best-snapshot.pkl", "rb") as f:
        snap = pickle.load(f)
    stripped = {k: v for k, v in snap.items() if k not in ("G", "D")}
    with open(deliv_b / "modelB_best840_G_ema.pkl", "wb") as f:
        pickle.dump(stripped, f)
    shutil.copy2(
        EXP_DIR / "modelB_aux_cls" / "grids" / "fakes_000840.png",
        deliv_b / "fakes_000840.png",
    )
    shutil.copy2(
        EXP_DIR / "modelB_aux_cls" / "audit_best840" / "generated_vs_nearest_real.png",
        deliv_b / "generated_vs_nearest_real_modelB.png",
    )
    shutil.copy2(
        EXP_DIR / "modelB_aux_cls" / "audit_best840" / "audit_metrics.json",
        deliv_b / "audit_metrics_modelB.json",
    )
    shutil.copy2(
        EXP_DIR / "modelB_plus_C" / "audit_best840" / "generated_vs_nearest_real.png",
        deliv_b / "generated_vs_nearest_real_modelB_plus_C.png",
    )
    shutil.copy2(
        EXP_DIR / "modelB_plus_C" / "audit_best840" / "audit_metrics.json",
        deliv_b / "audit_metrics_modelB_plus_C.json",
    )

    zip_directory(
        EXP_DIR / "modelB_aux_cls" / "samples_best840_100perclass",
        deliv_b / "samples_modelB_best840_100perclass.zip",
    )
    zip_directory(
        EXP_DIR / "modelB_aux_cls" / "samples_best840_200perclass",
        deliv_b / "samples_modelB_best840_200perclass.zip",
    )
    zip_directory(
        EXP_DIR / "modelB_plus_C" / "samples_best840_100perclass",
        deliv_b / "samples_modelB_plus_C_best840_100perclass.zip",
    )
    zip_directory(
        EXP_DIR / "modelB_plus_C" / "samples_best840_200perclass",
        deliv_b / "samples_modelB_plus_C_best840_200perclass.zip",
    )

    # Also copy anti-memorization plates into reports/phase3_figures for direct report links
    shutil.copy2(
        EXP_DIR / "modelA_baseline" / "audit_best760" / "generated_vs_nearest_real.png",
        FIG_DIR / "audit_nn_modelA_760.png",
    )
    shutil.copy2(
        EXP_DIR / "modelB_aux_cls" / "audit_best840" / "generated_vs_nearest_real.png",
        FIG_DIR / "audit_nn_modelB_840.png",
    )
    shutil.copy2(
        EXP_DIR / "modelB_plus_C" / "audit_best840" / "generated_vs_nearest_real.png",
        FIG_DIR / "audit_nn_modelB_plus_C_840.png",
    )


def save_summary_json(evals: dict[str, dict[str, Any]]) -> None:
    summary = {
        "conditions": {},
        "ablation_deltas_vs_real_only": {},
        "ablation_deltas_vs_real_classic_aug": {},
    }
    ro_pv = evals["real_only"]["aggregate"]["plantvillage_test"]["f1_macro_mean"]
    ro_pd = evals["real_only"]["aggregate"]["plantdoc_external"]["f1_macro_mean"]
    ro_pdt = evals["real_only"]["aggregate"]["plantdoc_test_only"]["f1_macro_mean"]
    rc_pv = evals["real_classic_aug"]["aggregate"]["plantvillage_test"]["f1_macro_mean"]
    rc_pd = evals["real_classic_aug"]["aggregate"]["plantdoc_external"]["f1_macro_mean"]
    rc_pdt = evals["real_classic_aug"]["aggregate"]["plantdoc_test_only"]["f1_macro_mean"]

    for key, label, _ in CONDITIONS:
        agg = evals[key]["aggregate"]
        summary["conditions"][key] = {
            "label": label,
            "n_train_total": evals[key]["n_train_total"],
            "val_f1": agg["val"]["f1_macro_mean"],
            "pv_test_f1_mean": agg["plantvillage_test"]["f1_macro_mean"],
            "pv_test_f1_std": agg["plantvillage_test"]["f1_macro_std"],
            "pv_test_ci95": [
                agg["plantvillage_test"]["bootstrap_ci95_low_mean"],
                agg["plantvillage_test"]["bootstrap_ci95_high_mean"],
            ],
            "pd_ext_f1_mean": agg["plantdoc_external"]["f1_macro_mean"],
            "pd_ext_f1_std": agg["plantdoc_external"]["f1_macro_std"],
            "pd_ext_ci95": [
                agg["plantdoc_external"]["bootstrap_ci95_low_mean"],
                agg["plantdoc_external"]["bootstrap_ci95_high_mean"],
            ],
            "pd_test_f1_mean": agg["plantdoc_test_only"]["f1_macro_mean"],
            "pd_test_f1_std": agg["plantdoc_test_only"]["f1_macro_std"],
            "pd_test_ci95": [
                agg["plantdoc_test_only"]["bootstrap_ci95_low_mean"],
                agg["plantdoc_test_only"]["bootstrap_ci95_high_mean"],
            ],
        }
        summary["ablation_deltas_vs_real_only"][key] = {
            "d_pv_test_f1": round(agg["plantvillage_test"]["f1_macro_mean"] - ro_pv, 4),
            "d_pd_ext_f1": round(agg["plantdoc_external"]["f1_macro_mean"] - ro_pd, 4),
            "d_pd_test_f1": round(agg["plantdoc_test_only"]["f1_macro_mean"] - ro_pdt, 4),
        }
        summary["ablation_deltas_vs_real_classic_aug"][key] = {
            "d_pv_test_f1": round(agg["plantvillage_test"]["f1_macro_mean"] - rc_pv, 4),
            "d_pd_ext_f1": round(agg["plantdoc_external"]["f1_macro_mean"] - rc_pd, 4),
            "d_pd_test_f1": round(agg["plantdoc_test_only"]["f1_macro_mean"] - rc_pdt, 4),
        }

    (REPO_ROOT / "reports" / "phase3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    evals = load_eval_summaries()
    plot_fig1_generator_curves()
    plot_fig2_downstream_comparison(evals)
    plot_fig3_ablation_and_per_class(evals)
    plot_fig4_confusion_matrices(evals)
    plot_fig5_visual_plate()
    package_model_b_deliverables()
    save_summary_json(evals)
    print("Figures et livrables générés avec succès dans :", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
