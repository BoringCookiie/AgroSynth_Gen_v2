"""Computes paired group-level bootstrap tests (Delta F1, 95% CI, two-sided p-value)
from the already-saved EvalDenseNet121 checkpoints (3 seeds x 10 conditions).

Zero retraining: runs deterministic GPU inference on held-out PlantVillage Test
and PlantDoc External, then resamples the EXACT SAME group_ids across baseline
and candidate models at every bootstrap iteration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.stylegan_dataset import CLASS_NAMES, DEFAULT_RESOLUTION
from src.evaluation.classifier_eval import (
    MultiSourceLeafDataset,
    load_real_items,
    predict_dataset,
)
from src.models.classifiers import EvalDenseNet121
from src.training.train_aux_classifier import DEFAULT_NORM_MEAN, DEFAULT_NORM_STD

EXP_DIR = REPO_ROOT / "experiments" / "eval"
SEEDS = [42, 123, 456]
CONDITIONS = [
    "real_only",
    "real_classic_aug",
    "modelA_r1",
    "modelA_r2",
    "modelA_plus_C_r1",
    "modelA_plus_C_r2",
    "modelB_r1",
    "modelB_r2",
    "modelB_plus_C_r1",
    "modelB_plus_C_r2",
]


def paired_group_bootstrap_delta(
    y_true: np.ndarray,
    preds_cand: list[np.ndarray],
    preds_base: list[np.ndarray],
    group_ids: list[str],
    *,
    class_idx: int | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Vectorized paired group-level bootstrap via per-group confusion matrices."""
    group_to_indices: dict[str, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        group_to_indices.setdefault(gid, []).append(idx)
    unique_groups = sorted(group_to_indices.keys())
    n_groups = len(unique_groups)
    group_arrays = [np.asarray(group_to_indices[g], dtype=np.int64) for g in unique_groups]

    def _per_group_cms(yp: np.ndarray) -> np.ndarray:
        cms = np.zeros((n_groups, 25), dtype=np.float64)
        for g_idx, arr in enumerate(group_arrays):
            cms[g_idx] = np.bincount(y_true[arr] * 5 + yp[arr], minlength=25)
        return cms

    def _f1_from_cms(cms_batch: np.ndarray) -> np.ndarray:
        # cms_batch: (B, 5, 5)
        tp = np.diagonal(cms_batch, axis1=1, axis2=2)  # (B, 5)
        fp = cms_batch.sum(axis=1) - tp
        fn = cms_batch.sum(axis=2) - tp
        denom = 2.0 * tp + fp + fn
        f1s = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
        if class_idx is None:
            return f1s.mean(axis=1)
        return f1s[:, class_idx]

    cand_gcms = [_per_group_cms(pc) for pc in preds_cand]
    base_gcms = [_per_group_cms(pb) for pb in preds_base]

    # Observed delta across seeds
    obs_diffs = []
    for cg, bg in zip(cand_gcms, base_gcms):
        f_c = _f1_from_cms(cg.sum(axis=0).reshape(1, 5, 5))[0]
        f_b = _f1_from_cms(bg.sum(axis=0).reshape(1, 5, 5))[0]
        obs_diffs.append(float(f_c - f_b))
    obs_mean = float(np.mean(obs_diffs))

    # Draw (n_resamples, n_groups) multinomial group weights using exact same RNG draws
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_resamples, n_groups), dtype=np.float64)
    sampled = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    for b in range(n_resamples):
        weights[b] = np.bincount(sampled[b], minlength=n_groups)

    boot_deltas = np.zeros(n_resamples, dtype=np.float64)
    for cg, bg in zip(cand_gcms, base_gcms):
        cm_c = (weights @ cg).reshape(n_resamples, 5, 5)
        cm_b = (weights @ bg).reshape(n_resamples, 5, 5)
        boot_deltas += (_f1_from_cms(cm_c) - _f1_from_cms(cm_b))
    boot_deltas /= float(len(cand_gcms))

    ci_lo = float(np.percentile(boot_deltas, 2.5))
    ci_hi = float(np.percentile(boot_deltas, 97.5))
    p_le0 = float(np.mean(boot_deltas <= 0.0))
    p_ge0 = float(np.mean(boot_deltas >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    return {
        "n_groups": n_groups,
        "n_resamples": n_resamples,
        "obs_delta": obs_mean,
        "boot_mean": float(np.mean(boot_deltas)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "p_two_sided": p_two_sided,
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=DEFAULT_NORM_MEAN, std=DEFAULT_NORM_STD),
    ])

    pv_items = load_real_items(REPO_ROOT / "data" / "splits" / "v2" / "test.csv", REPO_ROOT)
    pd_items = load_real_items(REPO_ROOT / "data" / "splits" / "v2" / "plantdoc_external.csv", REPO_ROOT)
    pdt_items = [it for it in pd_items if it[3] == "TEST"]

    ds_pv = MultiSourceLeafDataset(pv_items, resolution=DEFAULT_RESOLUTION, transform=eval_tf)
    ds_pd = MultiSourceLeafDataset(pd_items, resolution=DEFAULT_RESOLUTION, transform=eval_tf)
    ds_pdt = MultiSourceLeafDataset(pdt_items, resolution=DEFAULT_RESOLUTION, transform=eval_tf)

    all_preds: dict[str, dict[str, list[np.ndarray]]] = {
        c: {"pv": [], "pd": [], "pdt": []} for c in CONDITIONS
    }
    y_true_splits: dict[str, np.ndarray] = {}

    for cond in CONDITIONS:
        for seed in SEEDS:
            ckpt_path = EXP_DIR / cond / f"best_eval_seed{seed}.pt"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = EvalDenseNet121(num_classes=len(CLASS_NAMES), dropout=0.2).to(device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            yt_pv, yp_pv = predict_dataset(model, ds_pv, device)
            yt_pd, yp_pd = predict_dataset(model, ds_pd, device)
            yt_pdt, yp_pdt = predict_dataset(model, ds_pdt, device)

            all_preds[cond]["pv"].append(yp_pv)
            all_preds[cond]["pd"].append(yp_pd)
            all_preds[cond]["pdt"].append(yp_pdt)
            y_true_splits["pv"] = yt_pv
            y_true_splits["pd"] = yt_pd
            y_true_splits["pdt"] = yt_pdt

    groups = {
        "pv": ds_pv.group_ids,
        "pd": ds_pd.group_ids,
        "pdt": ds_pdt.group_ids,
    }

    results: dict[str, Any] = {"macro_f1": {}, "per_class_highlights": {}}
    key_candidates = [
        "real_classic_aug",
        "modelA_r1",
        "modelA_plus_C_r1",
        "modelB_r1",
        "modelB_plus_C_r1",
        "modelA_r2",
        "modelA_plus_C_r2",
        "modelB_r2",
        "modelB_plus_C_r2",
    ]
    for base in ["real_only", "real_classic_aug"]:
        results["macro_f1"][f"vs_{base}"] = {}
        for cand in key_candidates:
            if cand == base:
                continue
            results["macro_f1"][f"vs_{base}"][cand] = {}
            for sp in ["pv", "pd", "pdt"]:
                res = paired_group_bootstrap_delta(
                    y_true_splits[sp],
                    all_preds[cand][sp],
                    all_preds[base][sp],
                    groups[sp],
                    n_resamples=2000,
                    seed=42,
                )
                results["macro_f1"][f"vs_{base}"][cand][sp] = res

    # Highlighted per-class paired tests
    highlights = [
        ("pd", "tylcv", 4, "modelA_plus_C_r1", "real_only"),
        ("pd", "tylcv", 4, "modelA_plus_C_r1", "real_classic_aug"),
        ("pd", "tylcv", 4, "modelB_plus_C_r1", "real_only"),
        ("pd", "tylcv", 4, "modelB_plus_C_r1", "real_classic_aug"),
        ("pv", "early_blight", 1, "modelB_plus_C_r1", "real_only"),
        ("pv", "early_blight", 1, "modelB_plus_C_r1", "real_classic_aug"),
        ("pv", "late_blight", 2, "modelB_plus_C_r1", "real_only"),
        ("pv", "late_blight", 2, "modelB_plus_C_r1", "real_classic_aug"),
        ("pd", "macro_1v2_B_plus_C", None, "modelB_plus_C_r1", "modelB_plus_C_r2"),
        ("pd", "macro_1v2_A_plus_C", None, "modelA_plus_C_r1", "modelA_plus_C_r2"),
    ]
    for sp, label, cidx, cand, base in highlights:
        key = f"{sp}_{label}__{cand}_vs_{base}"
        results["per_class_highlights"][key] = paired_group_bootstrap_delta(
            y_true_splits[sp],
            all_preds[cand][sp],
            all_preds[base][sp],
            groups[sp],
            class_idx=cidx,
            n_resamples=2000,
            seed=42,
        )

    out_path = REPO_ROOT / "reports" / "paired_bootstrap_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== PAIRED GROUP BOOTSTRAP (vs real_only) ===")
    for cand, d in results["macro_f1"]["vs_real_only"].items():
        print(
            f"{cand:18s} | "
            f"PV: {d['pv']['obs_delta']*100:+.2f} [{d['pv']['ci95_low']*100:+.2f},{d['pv']['ci95_high']*100:+.2f}] p={d['pv']['p_two_sided']:.4f} | "
            f"PD: {d['pd']['obs_delta']*100:+.2f} [{d['pd']['ci95_low']*100:+.2f},{d['pd']['ci95_high']*100:+.2f}] p={d['pd']['p_two_sided']:.4f} | "
            f"PDT: {d['pdt']['obs_delta']*100:+.2f} [{d['pdt']['ci95_low']*100:+.2f},{d['pdt']['ci95_high']*100:+.2f}] p={d['pdt']['p_two_sided']:.4f}"
        )

    print("\n=== PAIRED GROUP BOOTSTRAP (vs real_classic_aug) ===")
    for cand, d in results["macro_f1"]["vs_real_classic_aug"].items():
        print(
            f"{cand:18s} | "
            f"PV: {d['pv']['obs_delta']*100:+.2f} [{d['pv']['ci95_low']*100:+.2f},{d['pv']['ci95_high']*100:+.2f}] p={d['pv']['p_two_sided']:.4f} | "
            f"PD: {d['pd']['obs_delta']*100:+.2f} [{d['pd']['ci95_low']*100:+.2f},{d['pd']['ci95_high']*100:+.2f}] p={d['pd']['p_two_sided']:.4f} | "
            f"PDT: {d['pdt']['obs_delta']*100:+.2f} [{d['pdt']['ci95_low']*100:+.2f},{d['pdt']['ci95_high']*100:+.2f}] p={d['pdt']['p_two_sided']:.4f}"
        )

    print("\n=== HIGHLIGHTS ===")
    for k, r in results["per_class_highlights"].items():
        print(
            f"{k:52s} | delta={r['obs_delta']*100:+.2f} pts [{r['ci95_low']*100:+.2f}, {r['ci95_high']*100:+.2f}] p={r['p_two_sided']:.4f} sig={r['excludes_zero']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
