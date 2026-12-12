"""Builds and EXECUTES the complete, self-contained Jupyter Notebook
``notebooks/AgroSynth_Gen_Complete_Pipeline.ipynb`` with real stdout outputs
and real inline PNG figures (base64 display_data), 100% consistent with the IEEE paper.

Every code cell is genuinely executed in a shared Python namespace using the
repository's versioned files (``data/splits/v2/``, ``deliverables/``, ``reports/``),
so anyone cloning ``AgroSynth_Gen_v2`` can inspect all outputs directly on GitHub
OR re-run the entire notebook cleanly without needing the ignored ``experiments/`` folder.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import traceback
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "AgroSynth_Gen_Complete_Pipeline.ipynb"


def md_cell(text: str) -> dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def run_code_cell(code: str, ns: dict[str, Any], exec_count: int) -> dict[str, Any]:
    """Executes code in shared namespace `ns`, capturing real stdout and matplotlib figures."""
    stdout_buf = io.StringIO()
    outputs: list[dict[str, Any]] = []

    def _capture_show(*args: Any, **kwargs: Any) -> None:
        for fignum in plt.get_fignums():
            fig = plt.figure(fignum)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            outputs.append({
                "output_type": "display_data",
                "data": {
                    "image/png": b64,
                    "text/plain": ["<Figure>"],
                },
                "metadata": {},
            })
        plt.close("all")

    orig_show = plt.show
    plt.show = _capture_show  # type: ignore[assignment]
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(code, f"<cell-{exec_count}>", "exec"), ns)
        # Flush any open figures even if show() was not explicitly called
        if plt.get_fignums():
            _capture_show()
    except Exception:
        tb = traceback.format_exc()
        raise RuntimeError(f"Cell {exec_count} failed:\n{tb}")
    finally:
        plt.show = orig_show

    text_out = stdout_buf.getvalue()
    if text_out:
        stream_lines = [line + "\n" for line in text_out.splitlines()]
        outputs.insert(0, {
            "output_type": "stream",
            "name": "stdout",
            "text": stream_lines,
        })

    src_lines = [line + "\n" for line in code.strip("\n").splitlines()]
    if src_lines:
        src_lines[-1] = src_lines[-1].rstrip("\n")

    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": src_lines,
    }


CELLS: list[tuple[str, str]] = [
    ("md", r"""
# AgroSynth Gen — Complete Reproducible Pipeline, Datasets, Ablation Study & Paper Verification

**Repository:** `https://github.com/BoringCookiie/AgroSynth_Gen_v2`  
**Paper:** *AgroSynth Gen: From-Scratch Conditional StyleGAN2-ADA with Frozen Auxiliary Guidance and Validation-Calibrated Filtering for Few-Shot Tomato Leaf Disease Classification* (IEEE Conference Template, `paper/main.tex`)

---

## Executive Overview & Methodological Rules

This notebook documents and reproduces **step by step** every stage of the **AgroSynth Gen** project, with all quantitative outputs, statistical tests, and visual figures directly visible and verified for **100% consistency with the IEEE research paper**:

1. **100% From-Scratch Training (Zero Pretrained Weights):** All generative models (**Model A**, **Model B**), the auxiliary classifier (**`AuxResNet18`**), and all 30 downstream evaluation models (**`EvalDenseNet121`**, 10 conditions × 3 seeds) are initialized from random weights and trained strictly on the 500 real leaves of $\mathcal{D}_{\text{train}}$ (`100` per class, `64 × 64 px` RGB).
2. **Leak-Free Partitioning & External Field Shift:** PlantVillage is partitioned at the **physical leaf group level** (`leaf-map.json` + Union-Find `pHash d ≤ 6`, `0` cross-split duplicates) and paired with a curated **PlantDoc** external field benchmark (`1,861` crops / `458` image groups, `0` cross-dataset leakage at `d ≤ 10`).
3. **Strict Architectural Decoupling:** `AuxResNet18` (ResNet family) guides **Model B** and **Component C** (frozen weights), while final utility is measured exclusively by **`EvalDenseNet121`** (DenseNet family) at a **fixed budget of 1,600 gradient steps** across 3 seeds (`[42, 123, 456]`).
4. **Statistical Rigor:** Both marginal and **paired group-level bootstrap tests** ($B = 2{,}000$, strictly resampled by `group_id`) are reported on held-out PlantVillage Test ($\mathcal{D}_{\text{test}}^{\text{PV}}$), PlantDoc External ($\mathcal{D}_{\text{ext}}^{\text{PD}}$), and PlantDoc Official TEST ($\mathcal{D}_{\text{test}}^{\text{PD}}$).

> **Portability Note:** All real $64\times 64$ datasets (`deliverables/datasets_real/`), generated synthetic datasets (`deliverables/modelA/`, `deliverables/modelA_plus_C/`, `deliverables/modelB/`), and archived training/evaluation logs (`reports/phase3_metrics_archive/`) are versioned directly in this repository, so every cell in this notebook can be re-executed cleanly after cloning.
"""),

    ("md", r"""
---
## Step 1 — Environment, Hardware, Seeds & Portable Paths

We first verify the local execution environment (Python, PyTorch, CUDA GPU), load the frozen project seeds (`configs/seeds.yaml`), and configure portable repository paths.
"""),

    ("code", r"""
import csv
import io
import json
import platform
import sys
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

# Resolve repository root whether launched from repo root or notebooks/
CWD = Path.cwd().resolve()
REPO_ROOT = CWD if (CWD / "configs" / "seeds.yaml").is_file() else CWD.parent
assert (REPO_ROOT / "configs" / "seeds.yaml").is_file(), f"Repo root not found from {CWD}"

SPLITS_DIR = REPO_ROOT / "data" / "splits" / "v2"
ARCHIVE_DIR = REPO_ROOT / "reports" / "phase3_metrics_archive"
DELIV_DIR = REPO_ROOT / "deliverables"
REPORTS_DIR = REPO_ROOT / "reports"

CLASS_NAMES = ["healthy", "early_blight", "late_blight", "septoria_leaf_spot", "tylcv"]
CLASS_LABELS = ["Healthy", "Early Blight", "Late Blight", "Septoria", "TYLCV"]

seeds_cfg = yaml.safe_load((REPO_ROOT / "configs" / "seeds.yaml").read_text(encoding="utf-8"))

print("=== Environment & Hardware ===")
print(f"Repository root : {REPO_ROOT}")
print(f"OS / Python     : {platform.system()} {platform.release()} | Python {sys.version.split()[0]}")
print(f"PyTorch / CUDA  : {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU             : {props.name} ({props.total_memory / (1024**3):.2f} GB VRAM)")
print("\n=== Frozen Project Seeds (configs/seeds.yaml) ===")
print(json.dumps(seeds_cfg, indent=2))
"""),

    ("md", r"""
---
## Step 2 — Dataset Engineering: Before vs. After Improvements & Anti-Leakage Verification

Before training any model, raw agricultural benchmarks contain severe pitfalls:
- **PlantVillage (raw: `11,628` images across 5 tomato classes)** contains multi-angle photographs of the same physical leaf (`leaf-map.json`), untracked singletons, and black-background outliers (`148` pure-black images in `late_blight`). Random splitting causes massive multi-view leakage.
- **PlantDoc (raw field detection dataset)** contains mixed healthy/diseased images, non-tomato species (`Basil...`), contaminated slides (`tylcv-seminar-1-638.jpg`), herbicide-damaged leaves (`glyphosate.jpg`), degenerate tiny bounding boxes, contradictory exact duplicates (`d = 0`), and images overlapping PlantVillage (`pHash d ≤ 10`).

The cell below prints the **exact Before vs. After curation summary** and verifies directly on the frozen CSV manifests that **zero `group_id` overlaps** exist between $\mathcal{D}_{\text{train}}$, $\mathcal{D}_{\text{val}}$, and $\mathcal{D}_{\text{test}}^{\text{PV}}$.
"""),

    ("code", r"""
def read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

train_pool = read_csv_rows(SPLITS_DIR / "train_pool.csv")
train_red  = read_csv_rows(SPLITS_DIR / "train_reduced.csv")
val_rows   = read_csv_rows(SPLITS_DIR / "val.csv")
test_rows  = read_csv_rows(SPLITS_DIR / "test.csv")
excl_rows  = read_csv_rows(SPLITS_DIR / "plantvillage_excluded.csv")
pd_rows    = read_csv_rows(SPLITS_DIR / "plantdoc_external.csv")
pd_test    = [r for r in pd_rows if r.get("pd_split") == "TEST"]

print("=== BEFORE vs. AFTER DATASET CURATION (5 Tomato Classes) ===")
print(f"PlantVillage Raw (5 classes)         : {len(train_pool) + len(val_rows) + len(test_rows) + len(excl_rows):,} images (256x256, multi-view duplicates + untracked)")
print(f"  -> Excluded (outside leaf-map P1)  : {len(excl_rows):,} images (tracked in plantvillage_excluded.csv)")
print(f"  -> Curated tracked-leaf corpus     : {len(train_pool) + len(val_rows) + len(test_rows):,} images (Union-Find leaf-map + pHash d<=6 grouped)")
print(f"     * D_train (train_reduced, 64x64): {len(train_red):,} images (100/class — ONLY real training set)")
print(f"     * D_val   (val, 64x64)          : {len(val_rows):,} images ({len({r['group_id'] for r in val_rows})} groups, 48/class)")
print(f"     * D_test^PV (test, 64x64)       : {len(test_rows):,} images ({len({r['group_id'] for r in test_rows})} groups)")
print(f"PlantDoc External Curated (C1 64x64) : {len(pd_rows):,} crops / {len({r['group_id'] for r in pd_rows})} groups "
      f"(Official TEST: {len(pd_test)} crops / {len({r['group_id'] for r in pd_test})} groups)")

# Exact per-class table matching Table II of the IEEE paper
print("\n=== Table II: Per-Class Partition Breakdown (Exact Verification) ===")
header = f"{'Class':20s} | {'Pool (img/gr)':14s} | {'D_train':7s} | {'D_val':9s} | {'PV Test':10s} | {'PD Ext (cr/gr)':14s} | {'PD TEST':9s}"
print(header)
print("-" * len(header))
for cls in CLASS_NAMES:
    tp_c = [r for r in train_pool if r["class"] == cls]
    tr_c = [r for r in train_red  if r["class"] == cls]
    va_c = [r for r in val_rows   if r["class"] == cls]
    te_c = [r for r in test_rows  if r["class"] == cls]
    pd_c = [r for r in pd_rows    if r["class"] == cls]
    pt_c = [r for r in pd_test    if r["class"] == cls]
    print(
        f"{cls:20s} | "
        f"{len(tp_c):4d} / {len({r['group_id'] for r in tp_c}):3d}     | "
        f"{len(tr_c):7d} | "
        f"{len(va_c):3d} / {len({r['group_id'] for r in va_c}):2d}  | "
        f"{len(te_c):3d} / {len({r['group_id'] for r in te_c}):2d}   | "
        f"{len(pd_c):4d} / {len({r['group_id'] for r in pd_c}):3d}     | "
        f"{len({r['group_id'] for r in pt_c}):2d} / {len(pt_c):2d}"
    )

# Anti-leakage assertion on group_ids
g_tr = {r["group_id"] for r in train_pool}
g_va = {r["group_id"] for r in val_rows}
g_te = {r["group_id"] for r in test_rows}
assert len(g_tr & g_va) == 0 and len(g_tr & g_te) == 0 and len(g_va & g_te) == 0
print("\n[OK] Zero group_id overlap across train_pool / D_val / D_test^PV (0 cross-split leakage).")
"""),

    ("md", r"""
### Visual Comparison of Real Curated Datasets: Studio ($\mathcal{D}_{\text{train}}$, PlantVillage) vs. Field ($\mathcal{D}_{\text{ext}}^{\text{PD}}$, PlantDoc)

Loading samples directly from the packaged $64\times 64$ archives in `deliverables/datasets_real/` highlights the severe **studio-to-field domain shift** (uniform gray laboratory background vs. complex outdoor soil, shadows, and overlapping foliage).
"""),

    ("code", r"""
def load_samples_from_zip(zip_path: Path, per_class: int = 3, is_plantdoc: bool = False) -> dict[str, list[Image.Image]]:
    out = {c: [] for c in CLASS_NAMES}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        ds_matches = [n for n in names if n.endswith("dataset.json")]
        if not is_plantdoc and ds_matches:
            ds_entry = ds_matches[0]
            prefix = ds_entry[:-len("dataset.json")]
            ds = json.loads(zf.read(ds_entry).decode("utf-8"))["labels"]
            by_cls = {c: [] for c in CLASS_NAMES}
            for rel, cid in ds:
                by_cls[CLASS_NAMES[int(cid)]].append(prefix + rel.replace("\\", "/"))
            for c in CLASS_NAMES:
                picks = [0, len(by_cls[c]) // 3, (2 * len(by_cls[c])) // 3][:per_class]
                for idx in picks:
                    out[c].append(Image.open(io.BytesIO(zf.read(by_cls[c][idx]))).convert("RGB"))
        else:
            for c in CLASS_NAMES:
                c_files = [n for n in names if f"/{c}/" in f"/{n}" and n.lower().endswith(".png")]
                picks = [0, len(c_files) // 3, (2 * len(c_files)) // 3][:per_class]
                for idx in picks:
                    out[c].append(Image.open(io.BytesIO(zf.read(c_files[idx]))).convert("RGB"))
    return out

pv_imgs = load_samples_from_zip(DELIV_DIR / "datasets_real" / "plantvillage_train_reduced_64x64.zip", per_class=3)
pd_imgs = load_samples_from_zip(DELIV_DIR / "datasets_real" / "plantdoc_external_c1_64x64.zip", per_class=3, is_plantdoc=True)

fig, axes = plt.subplots(5, 2, figsize=(8.8, 7.0))
fig.suptitle("Real Curated Datasets (64x64 px): Studio PlantVillage (D_train) vs. Field PlantDoc (D_ext)", fontsize=11.5, fontweight="bold")
for row, (cls, lbl) in enumerate(zip(CLASS_NAMES, CLASS_LABELS)):
    for col, (imgs_dict, title) in enumerate([(pv_imgs, "PlantVillage Studio (D_train)"), (pd_imgs, "PlantDoc Field Crops (D_ext)")]):
        strip = Image.new("RGB", (64 * 3 + 4, 64), (245, 245, 245))
        for k, im in enumerate(imgs_dict[cls]):
            strip.paste(im.resize((64, 64)), (k * 66, 0))
        ax = axes[row, col]
        ax.imshow(strip)
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(title, fontsize=10, fontweight="bold")
        if col == 0:
            ax.set_ylabel(lbl, fontsize=9.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
"""),

    ("md", r"""
---
## Step 3 — Frozen Auxiliary Classifier (`AuxResNet18`) & From-Scratch StyleGAN2-ADA (Model A vs. Model B)

### 3.1 Auxiliary Classifier $C_{\text{aux}}$ (`AuxResNet18`)
Trained **100% from scratch** strictly on the 500 real images of $\mathcal{D}_{\text{train}}$ (adapted $64\times 64$ stem `Conv2d(3, 64, 3×3, stride=1)` without initial max-pooling), selected on $\mathcal{D}_{\text{val}}$, and then **permanently frozen**. It is never reused as the final evaluation classifier.
"""),

    ("code", r"""
aux_sum = json.loads((ARCHIVE_DIR / "aux_resnet18_v2" / "summary.json").read_text(encoding="utf-8"))
aux_hist = json.loads((ARCHIVE_DIR / "aux_resnet18_v2" / "history.json").read_text(encoding="utf-8"))

print("=== AuxResNet18 (Frozen C_aux) Summary ===")
print(f"Architecture     : {aux_sum['arch']} (from scratch on 500 real images)")
print(f"Best Epoch       : {aux_sum['best_epoch']} (elapsed: {aux_sum['elapsed_sec']:.1f} s)")
print(f"Best Val F1      : {aux_sum['best_val_f1_macro']:.4f} | Best Val Acc: {aux_sum['best_val_accuracy']*100:.2f}%")
print("Per-class Val F1 :", {k: round(v, 4) for k, v in aux_sum["val_per_class_f1"].items()})

epochs = [h["epoch"] for h in aux_hist]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6))
ax1.plot(epochs, [h["train_loss"] for h in aux_hist], label="Train Loss", color="#2563eb")
ax1.plot(epochs, [h["val_loss"] for h in aux_hist], label="Val Loss (D_val)", color="#dc2626")
ax1.axvline(aux_sum["best_epoch"], color="#059669", ls="--", alpha=0.7, label=f"Best epoch ({aux_sum['best_epoch']})")
ax1.set_title("AuxResNet18 Loss Curve"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
ax1.set_ylim(0, 2.2); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=8.5)

ax2.plot(epochs, [h["train_acc"] for h in aux_hist], label="Train Accuracy", color="#2563eb")
ax2.plot(epochs, [h["val_f1_macro"] for h in aux_hist], label="Val Macro-F1 (D_val)", color="#059669")
ax2.axvline(aux_sum["best_epoch"], color="#059669", ls="--", alpha=0.7)
ax2.set_title("AuxResNet18 Validation Convergence (Best F1 = 0.9711)"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Score")
ax2.set_ylim(0.2, 1.03); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=8.5)
plt.tight_layout()
plt.show()
"""),

    ("md", r"""
### 3.2 Conditional StyleGAN2-ADA Training Dynamics: Model A (Baseline) vs. Model B (+Frozen `AuxResNet18`)

Both generators share the **exact same architecture, seed (`42`), and training budget (`1,000 kimg` = 2,000 passes over 500 images)**, with snapshots and validation audits every `40 kimg`. **Model B** adds the warmed-up auxiliary class-consistency loss ($\lambda_{\text{aux}} = 0.1$, linear warmup `100 kimg`) via frozen `AuxResNet18`.
"""),

    ("code", r"""
def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

a_sum = json.loads((ARCHIVE_DIR / "modelA_baseline" / "summary.json").read_text(encoding="utf-8"))
b_sum = json.loads((ARCHIVE_DIR / "modelB_aux_cls"  / "summary.json").read_text(encoding="utf-8"))
a_cfg = json.loads((ARCHIVE_DIR / "modelA_baseline" / "run_config.json").read_text(encoding="utf-8"))
b_cfg = json.loads((ARCHIVE_DIR / "modelB_aux_cls"  / "run_config.json").read_text(encoding="utf-8"))
a_val = load_jsonl(ARCHIVE_DIR / "modelA_baseline" / "val_metrics.jsonl")
b_val = load_jsonl(ARCHIVE_DIR / "modelB_aux_cls"  / "val_metrics.jsonl")

print("=== Generator Training Comparison (Identical 1,000 kimg Budget) ===")
print(f"Model A (Baseline)  : best={a_sum['best_kimg']} kimg | best val_KID={a_sum['best_val_kid']:.5f} | runtime={a_sum['elapsed_sec']/3600:.2f} h | ops={a_sum['ops_mode']}")
print(f"Model B (+AuxRes18) : best={b_sum['best_kimg']} kimg | best val_KID={b_sum['best_val_kid']:.5f} | runtime={b_sum['elapsed_sec']/3600:.2f} h | lambda_aux={b_cfg['config']['aux_cls_weight']} (warmup {b_cfg['config']['aux_warmup_kimg']} kimg)")

a_k = [r["kimg"] for r in a_val]
b_k = [r["kimg"] for r in b_val]

fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8))
axes[0, 0].plot(a_k, [r["val_kid_mean"] for r in a_val], "-o", ms=3, color="#2563eb", label="Model A (best: 760 kimg)")
axes[0, 0].plot(b_k, [r["val_kid_mean"] for r in b_val], "-s", ms=3, color="#059669", label="Model B (best: 840 kimg)")
axes[0, 0].set_title("(a) Validation KID on D_val (lower is better)"); axes[0, 0].set_xlabel("kimg"); axes[0, 0].set_ylabel("KID")
axes[0, 0].grid(True, alpha=0.25); axes[0, 0].legend(fontsize=8.5)

axes[0, 1].plot(a_k, [r["val_fid"] for r in a_val], "-o", ms=3, color="#2563eb", label="Model A (best 760: 98.52)")
axes[0, 1].plot(b_k, [r["val_fid"] for r in b_val], "-s", ms=3, color="#059669", label="Model B (best 840: 85.82)")
axes[0, 1].set_title("(b) Validation FID on D_val (lower is better)"); axes[0, 1].set_xlabel("kimg"); axes[0, 1].set_ylabel("FID")
axes[0, 1].grid(True, alpha=0.25); axes[0, 1].legend(fontsize=8.5)

axes[1, 0].plot(a_k, [r["ada_p"] for r in a_val], "-o", ms=3, color="#2563eb", label="Model A")
axes[1, 0].plot(b_k, [r["ada_p"] for r in b_val], "-s", ms=3, color="#059669", label="Model B")
axes[1, 0].axhline(0.85, color="#dc2626", ls=":", label="Saturation bound (0.85)")
axes[1, 0].set_title("(c) Adaptive Discriminator Augmentation p (r_t = 0.6)"); axes[1, 0].set_xlabel("kimg"); axes[1, 0].set_ylabel("p")
axes[1, 0].set_ylim(0, 0.92); axes[1, 0].grid(True, alpha=0.25); axes[1, 0].legend(fontsize=8.5)

axes[1, 1].plot(a_k, [r["intra_class_cos_dist_mean"] for r in a_val], "-o", ms=3, color="#2563eb", label="Intra-cls div (A)")
axes[1, 1].plot(b_k, [r["intra_class_cos_dist_mean"] for r in b_val], "-s", ms=3, color="#059669", label="Intra-cls div (B)")
axes[1, 1].plot(a_k, [r["nn_train_cos_dist_mean"] for r in a_val], "--", color="#2563eb", alpha=0.65, label="NN dist D_train (A)")
axes[1, 1].plot(b_k, [r["nn_train_cos_dist_mean"] for r in b_val], "--", color="#059669", alpha=0.65, label="NN dist D_train (B)")
axes[1, 1].set_title("(d) Diversity & Anti-Memorization NN Distance"); axes[1, 1].set_xlabel("kimg"); axes[1, 1].set_ylabel("Cosine dist.")
axes[1, 1].grid(True, alpha=0.25); axes[1, 1].legend(fontsize=7.8, ncol=2)

plt.tight_layout()
plt.show()
"""),

    ("md", r"""
---
## Step 4 — Component C: Validation-Calibrated Three-Gate Filtering & Anti-Memorization Audit

Using frozen `AuxResNet18`, **Component C** calibrates three rejection thresholds **strictly on $\mathcal{D}_{\text{val}}$** (never touching any test split):
1. **Class confidence:** $p(c \mid \hat{x}) \ge \tau_{\text{conf}} = 0.9000$
2. **Anti-memorization distance to $\mathcal{D}_{\text{train}}$:** $d_{\text{NN}}(\hat{x}, \mathcal{D}_{\text{train}}^{(c)}) \ge \tau_{\text{nn}} = 0.00296$
3. **Anti-duplicate distance within accepted synthetic pool:** $d_{\text{NN}}(\hat{x}, \mathcal{S}_{\text{acc}}^{(c)}) \ge \tau_{\text{dup}} = 0.00217$

Below we display the per-class filtering statistics, the complete **Generative Quality & Anti-Memorization Audit (Table IV)** comparing **A, A+C, B, and B+C**, visual comparisons of generated leaves loaded directly from the packaged deliverables ZIPs, and the anti-memorization nearest-neighbor audit plate.
"""),

    ("code", r"""
cal = json.loads((ARCHIVE_DIR / "modelB_plus_C" / "samples_best840_100perclass" / "val_threshold_calibration.json").read_text(encoding="utf-8"))
man_ac = json.loads((ARCHIVE_DIR / "modelA_plus_C" / "samples_best760_100perclass" / "filtering_manifest.json").read_text(encoding="utf-8"))
man_bc = json.loads((ARCHIVE_DIR / "modelB_plus_C" / "samples_best840_100perclass" / "filtering_manifest.json").read_text(encoding="utf-8"))

print(f"=== Validation-Calibrated Thresholds (D_val acc={cal['val_accuracy']*100:.2f}%) ===")
print(f"tau_conf = {cal['tau_conf']:.4f} | tau_nn = {cal['tau_nn']:.5f} | tau_dup = {cal['tau_dup']:.5f}")

for label, man in [("Model A+C (100/class)", man_ac), ("Model B+C (100/class)", man_bc)]:
    print(f"\n--- {label} ---")
    for cls in CLASS_NAMES:
        st = man["per_class_stats"][cls]
        print(f"  {cls:20s}: acc={st['accepted']:3d}/{st['tried']:4d} ({st['acceptance_rate']*100:5.1f}%) | "
              f"rej_conf={st['rejected_conf']:3d} | rej_nn={st['rejected_nn_train']:3d} | rej_dup={st['rejected_dup_syn']:4d}")

# Table IV: Complete Generative & Anti-Memorization Audit
audits = [
    ("Model A (760 kimg)",   json.loads((DELIV_DIR / "modelA" / "audit_metrics.json").read_text(encoding="utf-8"))),
    ("Model A+C (760 kimg)", json.loads((DELIV_DIR / "modelA_plus_C" / "audit_metrics.json").read_text(encoding="utf-8"))),
    ("Model B (840 kimg)",   json.loads((DELIV_DIR / "modelB" / "audit_metrics_modelB.json").read_text(encoding="utf-8"))),
    ("Model B+C (840 kimg)", json.loads((DELIV_DIR / "modelB" / "audit_metrics_modelB_plus_C.json").read_text(encoding="utf-8"))),
]
print("\n=== Table IV: Generative Quality & Anti-Memorization Audit (500 Images, 100/Class) ===")
hdr = f"{'Variant':22s} | {'val_KID':15s} | {'val_FID':7s} | {'pHash<=6 (min)':14s} | {'NN cos (min)':12s} | {'Intra-Cls Div':13s} | {'Syn cos<0.03':12s}"
print(hdr)
print("-" * len(hdr))
for name, au in audits:
    print(
        f"{name:22s} | "
        f"{au['val_kid_mean']:.4f} ± {au['val_kid_std']:.4f} | "
        f"{au['val_fid']:7.2f} | "
        f"{au['phash_duplication']['syn_to_train_le6_rate']*100:5.1f}% (min={au['phash_duplication']['syn_to_train_min_hamming']}) | "
        f"{au['nn_train_cos_dist']['min']:12.4f} | "
        f"{au['diversity']['intra_class_cos_dist_mean']:13.4f} | "
        f"{au['intra_syn_nn_cos_dist']['dup_rate_cos_lt_0_03']*100:11.1f}%"
    )
"""),

    ("code", r"""
# Visual Comparison Plate directly from packaged ZIP deliverables + Anti-Memorization Plate
zip_sources = [
    ("Real (D_train)",      DELIV_DIR / "datasets_real" / "plantvillage_train_reduced_64x64.zip"),
    ("Model A (760 kimg)",  DELIV_DIR / "modelA"        / "samples_best760_100perclass.zip"),
    ("Model A+C (Filtered)",DELIV_DIR / "modelA_plus_C" / "samples_modelA_plus_C_best760_100perclass.zip"),
    ("Model B (840 kimg)",  DELIV_DIR / "modelB"        / "samples_modelB_best840_100perclass.zip"),
    ("Model B+C (Filtered)",DELIV_DIR / "modelB"        / "samples_modelB_plus_C_best840_100perclass.zip"),
]

loaded = [(title, load_samples_from_zip(zp, per_class=3)) for title, zp in zip_sources]

fig, axes = plt.subplots(5, 5, figsize=(12.2, 6.2))
fig.suptitle("Visual Comparison Across All 5 Tomato Classes (64x64 px): Real vs. Model A, A+C, B, B+C", fontsize=11.5, fontweight="bold")
for col, (title, d_imgs) in enumerate(loaded):
    for row, (cls, lbl) in enumerate(zip(CLASS_NAMES, CLASS_LABELS)):
        strip = Image.new("RGB", (64 * 3 + 4, 64), (245, 245, 245))
        for k, im in enumerate(d_imgs[cls]):
            strip.paste(im.resize((64, 64)), (k * 66, 0))
        ax = axes[row, col]
        ax.imshow(strip)
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(title, fontsize=9.5, fontweight="bold")
        if col == 0:
            ax.set_ylabel(lbl, fontsize=9.2, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Anti-memorization visual plate (Model B+C)
am_img = Image.open(DELIV_DIR / "modelB" / "generated_vs_nearest_real_modelB_plus_C.png")
fig, ax = plt.subplots(figsize=(9.5, 6.0))
ax.imshow(am_img)
ax.axis("off")
ax.set_title("Anti-Memorization Visual Audit — Model B+C (4 Closest Synthetic-to-Real Pairs per Class, 0.0% pHash<=6)", fontsize=10.5, fontweight="bold")
plt.tight_layout()
plt.show()
"""),

    ("md", r"""
---
## Step 5 — Downstream Classification Benchmark (`EvalDenseNet121`, 10 Conditions × 3 Seeds) & Paired Group-Level Bootstrap

All 10 conditions are trained **100% from scratch** with **`EvalDenseNet121`** for an **identical optimization budget of 1,600 gradient steps** (`batch_size = 32`, `AdamW`, `lr = 1e-3`, `dropout = 0.2`, `label_smoothing = 0.05`) across 3 independent seeds (`[42, 123, 456]`). Online classical augmentations are **disabled** in all 8 synthetic conditions to isolate the pure generative effect against `real_classic_aug`.
"""),

    ("code", r"""
CONDITIONS = [
    ("real_only",        "Real Only",       "#64748b"),
    ("real_classic_aug", "Real + Aug.",     "#334155"),
    ("modelA_r1",        "Model A (1:1)",   "#2563eb"),
    ("modelA_r2",        "Model A (2:1)",   "#93c5fd"),
    ("modelA_plus_C_r1", "Model A+C (1:1)", "#0284c7"),
    ("modelA_plus_C_r2", "Model A+C (2:1)", "#7dd3fc"),
    ("modelB_r1",        "Model B (1:1)",   "#10b981"),
    ("modelB_r2",        "Model B (2:1)",   "#6ee7b7"),
    ("modelB_plus_C_r1", "Model B+C (1:1)", "#047857"),
    ("modelB_plus_C_r2", "Model B+C (2:1)", "#a7f3d0"),
]

evals = {
    k: json.loads((ARCHIVE_DIR / "eval" / k / "eval_summary.json").read_text(encoding="utf-8"))
    for k, _, _ in CONDITIONS
}

print("=== Table V: Complete 10-Condition Downstream Benchmark (EvalDenseNet121, 3 Seeds, Marginal 95% Group CI) ===")
hdr = f"{'Condition':18s} | {'N_tr':4s} | {'D_val F1':15s} | {'PV Test F1 [95% CI]':32s} | {'PD Ext F1 [95% CI]':32s} | {'PD TEST F1':15s}"
print(hdr)
print("-" * len(hdr))
for k, _, _ in CONDITIONS:
    d = evals[k]
    a = d["aggregate"]
    va, pv, pd, pt = a["val"], a["plantvillage_test"], a["plantdoc_external"], a["plantdoc_test_only"]
    print(
        f"{k:18s} | {d['n_train_total']:4d} | "
        f"{va['f1_macro_mean']:.4f} ± {va['f1_macro_std']:.4f} | "
        f"{pv['f1_macro_mean']:.4f} ± {pv['f1_macro_std']:.4f} [{pv['bootstrap_ci95_low_mean']:.4f},{pv['bootstrap_ci95_high_mean']:.4f}] | "
        f"{pd['f1_macro_mean']:.4f} ± {pd['f1_macro_std']:.4f} [{pd['bootstrap_ci95_low_mean']:.4f},{pd['bootstrap_ci95_high_mean']:.4f}] | "
        f"{pt['f1_macro_mean']:.4f} ± {pt['f1_macro_std']:.4f}"
    )

# Comparative 3-panel bar chart
labels = [lbl for _, lbl, _ in CONDITIONS]
colors = [col for _, _, col in CONDITIONS]
x = np.arange(len(CONDITIONS))
fig, axes = plt.subplots(3, 1, figsize=(11.2, 9.2), sharex=True)
for ax, (sp, title, ylim) in zip(axes, [
    ("plantvillage_test", "(a) PlantVillage Test (772 imgs / 190 groups) — Macro-F1", (0.915, 0.988)),
    ("plantdoc_external", "(b) PlantDoc External (1,861 crops / 458 groups) — Macro-F1", (0.165, 0.315)),
    ("plantdoc_test_only","(c) PlantDoc Official TEST (110 crops / 42 imgs) — Macro-F1", (0.09, 0.425)),
]):
    means = [evals[k]["aggregate"][sp]["f1_macro_mean"] for k, _, _ in CONDITIONS]
    stds  = [evals[k]["aggregate"][sp]["f1_macro_std"]  for k, _, _ in CONDITIONS]
    lo    = [evals[k]["aggregate"][sp]["bootstrap_ci95_low_mean"]  for k, _, _ in CONDITIONS]
    hi    = [evals[k]["aggregate"][sp]["bootstrap_ci95_high_mean"] for k, _, _ in CONDITIONS]
    bars = ax.bar(x, means, width=0.66, color=colors, edgecolor="#0f172a", lw=0.6, alpha=0.92, zorder=3)
    ax.errorbar(x, means, yerr=[np.array(means)-np.array(lo), np.array(hi)-np.array(means)],
                fmt="none", ecolor="#64748b", lw=1.0, capsize=3, alpha=0.6, zorder=4, label="95% group-bootstrap CI")
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor="#0f172a", lw=1.7, capsize=4, zorder=5, label="3-seed std. dev.")
    ax.axhline(means[0], color="#64748b", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(means[1], color="#1e293b", ls=":",  lw=1.0, alpha=0.8)
    best_i = int(np.argmax(means))
    for i, (b, m, s) in enumerate(zip(bars, means, stds)):
        ax.text(b.get_x()+b.get_width()/2, m+s+(ylim[1]-ylim[0])*0.018, f"{m:.4f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold" if i==best_i else "normal",
                color="#047857" if i==best_i else "#0f172a")
    ax.set_title(title, fontsize=10.2, fontweight="bold"); ax.set_ylabel("Macro-F1"); ax.set_ylim(*ylim); ax.grid(True, axis="y", alpha=0.25)
    if sp == "plantvillage_test":
        ax.legend(loc="lower right", fontsize=8.5)
axes[-1].set_xticks(x); axes[-1].set_xticklabels(labels, rotation=22, ha="right", fontsize=9.0)
plt.tight_layout()
plt.show()
"""),

    ("md", r"""
### 5.1 Paired Group-Level Bootstrap Tests ($B = 2{,}000$ Resamples, Exact Same `group_id` Clusters)

Marginal CIs include shared group sampling variance. Resampling the **exact same `group_id` clusters** for candidate and baseline on each bootstrap iteration directly tests $\Delta\text{F1} = \text{F1}_{\text{cand}} - \text{F1}_{\text{base}}$ and yields sharp 95% paired CIs and two-sided $p$-values (reproducing **Table VI** of the IEEE paper).
"""),

    ("code", r"""
paired = json.loads((REPORTS_DIR / "paired_bootstrap_results.json").read_text(encoding="utf-8"))

def fmt_p(r: dict) -> str:
    sig = "*" if r["excludes_zero"] else " "
    p_str = "<0.001" if r["p_two_sided"] < 0.001 else f"{r['p_two_sided']:.3f}"
    return f"{r['obs_delta']*100:+6.2f} [{r['ci95_low']*100:+6.2f},{r['ci95_high']*100:+6.2f}] (p={p_str}){sig}"

print("=== Table VI: Paired Group-Level Bootstrap Tests (B = 2,000, * = 95% CI excludes 0) ===")
for base_key, cands in [
    ("vs_real_only",        ["real_classic_aug", "modelA_r1", "modelA_plus_C_r1", "modelB_r1", "modelB_plus_C_r1"]),
    ("vs_real_classic_aug", ["modelA_r2", "modelA_plus_C_r1", "modelB_r1", "modelB_plus_C_r1"]),
]:
    print(f"\n--- Baseline: {base_key} ---")
    for c in cands:
        d = paired["macro_f1"][base_key][c]
        print(f"  {c:18s} | PV: {fmt_p(d['pv'])} | PD: {fmt_p(d['pd'])} | PDT: {fmt_p(d['pdt'])}")

print("\n--- Targeted Per-Class & Ratio Paired Tests ---")
for key in [
    "pd_tylcv__modelA_plus_C_r1_vs_real_classic_aug",
    "pd_tylcv__modelB_plus_C_r1_vs_real_classic_aug",
    "pd_macro_1v2_B_plus_C__modelB_plus_C_r1_vs_modelB_plus_C_r2",
    "pd_macro_1v2_A_plus_C__modelA_plus_C_r1_vs_modelA_plus_C_r2",
]:
    print(f"  {key:58s} | {fmt_p(paired['per_class_highlights'][key])}")
"""),

    ("md", r"""
---
## Step 6 — Per-Class F1 & Confusion Matrix Error Diagnosis

These diagnostics reveal **why** each model behaves as observed:
1. **Internally (PlantVillage Test):** `Model B+C (1:1)` resolves the primary bottleneck between *early blight* and *late blight* (`EB` recall `88% → 91%`, `EB→LB` confusion drops from `12%` to `7%`).
2. **Externally (PlantDoc Field Shift):** Synthetic augmentation drives a massive breakthrough on viral **`TYLCV`** (recall `25–26% → 48%` for `Model A+C 1:1`, `+21.55 pts`, $p < 0.001$), whereas **80–90% of real field `healthy` leaves** are misclassified as `septoria` or `early_blight` due to natural soil/foliage backgrounds absent from studio training leaves.
"""),

    ("code", r"""
# 1. Per-class F1 heatmaps
fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
row_labels = [lbl for _, lbl, _ in CONDITIONS]
for ax, sp, title, vmin, vmax in [
    (axes[0], "plantvillage_test", "(a) PlantVillage Test (Internal)", 0.89, 1.00),
    (axes[1], "plantdoc_external", "(b) PlantDoc External (Field Shift)", 0.00, 0.60),
]:
    mat = np.array([
        [np.mean([s[sp]["per_class"][c]["f1"] for s in evals[k]["per_seed"]]) for c in CLASS_NAMES]
        for k, _, _ in CONDITIONS
    ])
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASS_LABELS, rotation=18, ha="right", fontsize=8.8)
    ax.set_yticks(range(10)); ax.set_yticklabels(row_labels, fontsize=8.6)
    ax.set_title(title, fontsize=10.2, fontweight="bold")
    mid = (vmin + vmax) / 2.0
    for i in range(10):
        for j in range(5):
            v = mat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.0, color="white" if v > mid + 0.12*(vmax-vmin) else "#0f172a")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="F1")
plt.tight_layout()
plt.show()

# 2. Row-normalized confusion matrices (4 key conditions)
selected = [
    ("real_only",        "Real Only"),
    ("real_classic_aug", "Real + Aug."),
    ("modelA_plus_C_r1", "Model A+C (1:1)"),
    ("modelB_plus_C_r1", "Model B+C (1:1)"),
]
short = ["Hea", "EB", "LB", "Sep", "TYL"]
fig, axes = plt.subplots(2, 4, figsize=(12.8, 6.0))
for r_i, (sp, r_lbl) in enumerate([("plantvillage_test", "PlantVillage Test"), ("plantdoc_external", "PlantDoc External")]):
    for c_i, (ck, ct) in enumerate(selected):
        ax = axes[r_i, c_i]
        cm_mean = np.mean([np.asarray(s[sp]["confusion_matrix"], dtype=np.float64) for s in evals[ck]["per_seed"]], axis=0)
        cm_norm = cm_mean / np.maximum(cm_mean.sum(axis=1, keepdims=True), 1e-9)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        f1v = evals[ck]["aggregate"][sp]["f1_macro_mean"]
        ax.set_title(f"{ct}\n(F1 = {f1v:.4f})", fontsize=9.2, fontweight="bold")
        ax.set_xticks(range(5)); ax.set_xticklabels(short, fontsize=8.2)
        ax.set_yticks(range(5)); ax.set_yticklabels(short if c_i == 0 else [], fontsize=8.2)
        if c_i == 0:
            ax.set_ylabel(f"{r_lbl}\nTrue Class", fontsize=8.8, fontweight="bold")
        if r_i == 1:
            ax.set_xlabel("Predicted Class", fontsize=8.2)
        for r in range(5):
            for c in range(5):
                v = cm_norm[r, c]
                ax.text(c, r, f"{v*100:.0f}", ha="center", va="center", fontsize=7.8, color="white" if v > 0.55 else "#0f172a")
plt.tight_layout()
plt.show()
"""),

    ("md", r"""
---
## Step 7 — Automated Paper ↔ Notebook Numerical Consistency Check

The final cell programmatically verifies that every headline figure reported in the IEEE paper (`paper/main.tex`, Tables II–VI) matches the saved experimental outputs in this repository to 4 decimal places.
"""),

    ("code", r"""
checks = {
    "AuxResNet18 val F1"                 : (round(aux_sum["best_val_f1_macro"], 4), 0.9711),
    "Model A val_KID (760 kimg)"         : (round(audits[0][1]["val_kid_mean"], 4), 0.0319),
    "Model A val_FID (760 kimg)"         : (round(audits[0][1]["val_fid"], 2), 98.52),
    "Model B val_KID (840 kimg)"         : (round(audits[2][1]["val_kid_mean"], 4), 0.0263),
    "Model B val_FID (840 kimg)"         : (round(audits[2][1]["val_fid"], 2), 85.82),
    "Anti-memorization pHash<=6 (all 4)" : (max(a[1]["phash_duplication"]["syn_to_train_le6_rate"] for a in audits), 0.0),
    "PV Test F1 real_only"               : (round(evals["real_only"]["aggregate"]["plantvillage_test"]["f1_macro_mean"], 4), 0.9552),
    "PV Test F1 real_classic_aug"        : (round(evals["real_classic_aug"]["aggregate"]["plantvillage_test"]["f1_macro_mean"], 4), 0.9605),
    "PV Test F1 modelB_plus_C_r1"        : (round(evals["modelB_plus_C_r1"]["aggregate"]["plantvillage_test"]["f1_macro_mean"], 4), 0.9630),
    "PD Ext F1 real_only"                : (round(evals["real_only"]["aggregate"]["plantdoc_external"]["f1_macro_mean"], 4), 0.2180),
    "PD Ext F1 real_classic_aug"         : (round(evals["real_classic_aug"]["aggregate"]["plantdoc_external"]["f1_macro_mean"], 4), 0.2182),
    "PD Ext F1 modelA_plus_C_r1"         : (round(evals["modelA_plus_C_r1"]["aggregate"]["plantdoc_external"]["f1_macro_mean"], 4), 0.2636),
    "PD Ext F1 modelB_plus_C_r1"         : (round(evals["modelB_plus_C_r1"]["aggregate"]["plantdoc_external"]["f1_macro_mean"], 4), 0.2496),
    "PD TEST F1 modelB_plus_C_r1"        : (round(evals["modelB_plus_C_r1"]["aggregate"]["plantdoc_test_only"]["f1_macro_mean"], 4), 0.2907),
    "Paired PD A+C(1:1) vs aug (pts)"    : (round(paired["macro_f1"]["vs_real_classic_aug"]["modelA_plus_C_r1"]["pd"]["obs_delta"]*100, 2), 4.55),
    "Paired PD B+C(1:1) vs aug (pts)"    : (round(paired["macro_f1"]["vs_real_classic_aug"]["modelB_plus_C_r1"]["pd"]["obs_delta"]*100, 2), 3.15),
    "Paired PDT B+C(1:1) vs aug (pts)"   : (round(paired["macro_f1"]["vs_real_classic_aug"]["modelB_plus_C_r1"]["pdt"]["obs_delta"]*100, 2), 6.93),
    "Paired TYLCV A+C(1:1) vs aug (pts)" : (round(paired["per_class_highlights"]["pd_tylcv__modelA_plus_C_r1_vs_real_classic_aug"]["obs_delta"]*100, 2), 21.55),
    "Paired 1:1 vs 2:1 B+C on PD (pts)"  : (round(paired["per_class_highlights"]["pd_macro_1v2_B_plus_C__modelB_plus_C_r1_vs_modelB_plus_C_r2"]["obs_delta"]*100, 2), 1.95),
}

for label, (actual, expected) in checks.items():
    assert actual == expected, f"Mismatch for {label}: {actual} != {expected}"
    print(f"  [PASS] {label:38s}: {actual} == {expected}")

print(f"\nALL {len(checks)}/{len(checks)} PAPER <-> NOTEBOOK CONSISTENCY CHECKS PASSED (100% EXACT MATCH)!")
"""),
]


def main() -> int:
    os.chdir(REPO_ROOT)
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    ns: dict[str, Any] = {}
    nb_cells: list[dict[str, Any]] = []
    exec_count = 0

    for kind, content in CELLS:
        if kind == "md":
            nb_cells.append(md_cell(content))
        else:
            exec_count += 1
            print(f"Executing code cell {exec_count}...", flush=True)
            nb_cells.append(run_code_cell(content, ns, exec_count))

    notebook = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (AgroSynth Gen)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.9",
                "mimetype": "text/x-python",
                "file_extension": ".py",
                "codemirror_mode": {"name": "ipython", "version": 3},
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NB_PATH.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    n_imgs = sum(
        1 for c in nb_cells if c["cell_type"] == "code"
        for o in c["outputs"] if o["output_type"] == "display_data"
    )
    print(f"\nBuilt & executed notebook: {NB_PATH}")
    print(f"Cells: {len(nb_cells)} total ({exec_count} executed code cells, {n_imgs} embedded PNG figures)")
    print(f"File size: {NB_PATH.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
