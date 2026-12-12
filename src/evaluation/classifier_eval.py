"""Évaluation applicative (Phase 3) : classifieur EvalDenseNet121 sur 3 graines + bootstrap par group_id.

Implémente strictement le protocole statistique du projet :
- Architecture ``EvalDenseNet121`` (64x64, *from scratch*), distincte de ``AuxResNet18``.
- Comparaisons à **budget d'entraînement strictement identique** (nombre fixe de pas
  d'optimisation ``total_steps`` indépendant de la taille du jeu réel + synthétique).
- Entraînement sur 3 graines indépendantes (``configs/seeds.yaml`` : ``[42, 123, 456]``).
- Sélection du meilleur checkpoint uniquement sur ``data/splits/v2/val.csv`` (F1 macro).
- Évaluation finale unique sur :
  1. ``data/splits/v2/test.csv`` (interne PlantVillage, 772 images / 190 groupes) ;
  2. ``data/splits/v2/plantdoc_external.csv`` (externe terrain PlantDoc, 1 861 crops / 458 groupes)
     avec **IC 95 % bootstrap rééchantillonné strictement par ``group_id``** (1 000 tirages,
     ``bootstrap_seed = 42``) et rapport séparé sur le sous-ensemble ``pd_split == "TEST"``.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.stylegan_dataset import CLASS_NAMES, CLASS_TO_ID, DEFAULT_RESOLUTION, load_split_rows
from src.models.classifiers import EvalDenseNet121
from src.training.train_aux_classifier import DEFAULT_NORM_MEAN, DEFAULT_NORM_STD

REPO_ROOT = Path(__file__).resolve().parents[2]


class MultiSourceLeafDataset(Dataset):
    """Dataset combinant des images réelles (CSV) et optionnellement synthétiques (dataset.json)."""

    def __init__(
        self,
        items: list[tuple[Path, int, str, str]],  # (path, label, group_id, pd_split)
        *,
        resolution: int = DEFAULT_RESOLUTION,
        transform: Any = None,
    ) -> None:
        self.transform = transform
        self.images: list[Image.Image] = []
        self.labels: list[int] = []
        self.group_ids: list[str] = []
        self.pd_splits: list[str] = []

        for img_path, lbl, gid, pd_sp in items:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                if rgb.size != (resolution, resolution):
                    rgb = rgb.resize((resolution, resolution), Image.Resampling.LANCZOS)
                self.images.append(rgb.copy())
            self.labels.append(int(lbl))
            self.group_ids.append(gid)
            self.pd_splits.append(pd_sp)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = self.images[idx]
        tensor = self.transform(img) if self.transform is not None else transforms.ToTensor()(img)
        return tensor, self.labels[idx]


def load_real_items(csv_path: Path, repo_root: Path = REPO_ROOT) -> list[tuple[Path, int, str, str]]:
    rows = load_split_rows(csv_path)
    items: list[tuple[Path, int, str, str]] = []
    for row in rows:
        cls_name = row["class"].strip()
        if cls_name not in CLASS_TO_ID:
            raise ValueError(f"Classe inconnue dans {csv_path}: {cls_name!r}")
        p = repo_root / row["path"].strip()
        gid = row.get("group_id", row["path"]).strip()
        pd_sp = row.get("pd_split", "").strip()
        items.append((p, CLASS_TO_ID[cls_name], gid, pd_sp))
    return items


def load_synthetic_items(
    syn_dir: Path,
    *,
    max_per_class: int | None = None,
) -> list[tuple[Path, int, str, str]]:
    """Charge des images synthétiques depuis un dossier contenant ``dataset.json``."""
    ds_json = syn_dir / "dataset.json"
    if not ds_json.is_file():
        raise FileNotFoundError(f"dataset.json introuvable dans {syn_dir}")
    entries = json.loads(ds_json.read_text(encoding="utf-8"))["labels"]

    counts: dict[int, int] = {i: 0 for i in range(len(CLASS_NAMES))}
    items: list[tuple[Path, int, str, str]] = []
    for rel_path, cls_id in entries:
        cid = int(cls_id)
        if max_per_class is not None and counts[cid] >= max_per_class:
            continue
        p = syn_dir / rel_path
        if not p.is_file():
            raise FileNotFoundError(f"Image synthétique introuvable : {p}")
        items.append((p, cid, f"syn_{cid}_{counts[cid]}", "SYN"))
        counts[cid] += 1

    if max_per_class is not None:
        for cid, cnt in counts.items():
            if cnt < max_per_class:
                raise ValueError(
                    f"Classe {CLASS_NAMES[cid]} : seulement {cnt} images synthétiques disponibles "
                    f"dans {syn_dir} (demandé : {max_per_class})."
                )
    return items


def group_bootstrap_f1_macro(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: list[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Calcule l'IC 95 % bootstrap du F1 macro en rééchantillonnant strictement par ``group_id``."""
    group_to_indices: dict[str, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        group_to_indices.setdefault(gid, []).append(idx)

    unique_groups = sorted(group_to_indices.keys())
    n_groups = len(unique_groups)
    group_arrays = [np.asarray(group_to_indices[g], dtype=np.int64) for g in unique_groups]

    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        sampled_g = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_arrays[g] for g in sampled_g])
        scores[b] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)

    return {
        "n_groups": n_groups,
        "n_resamples": n_resamples,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "ci95_low": float(np.percentile(scores, 2.5)),
        "ci95_high": float(np.percentile(scores, 97.5)),
    }


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset: MultiSourceLeafDataset,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds: list[int] = []
    targets: list[int] = []
    for imgs, y in loader:
        logits = model(imgs.to(device, non_blocking=True))
        preds.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(y.tolist())
    return np.asarray(targets, dtype=np.int64), np.asarray(preds, dtype=np.int64)


def compute_split_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: list[str],
    *,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec_mac = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_mac = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(np.mean(y_true == y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist()
    boot = group_bootstrap_f1_macro(
        y_true,
        y_pred,
        group_ids,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    return {
        "n_samples": int(len(y_true)),
        "f1_macro": f1_mac,
        "precision_macro": prec_mac,
        "recall_macro": rec_mac,
        "accuracy": acc,
        "per_class": {
            cls: {
                "precision": float(report[cls]["precision"]),
                "recall": float(report[cls]["recall"]),
                "f1": float(report[cls]["f1-score"]),
                "support": int(report[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
        "confusion_matrix": cm,
        "bootstrap_f1_macro_95ci": boot,
    }


@dataclass
class DownstreamEvalConfig:
    experiment_name: str
    out_dir: str
    use_classic_aug: bool = False
    synthetic_dir: str | None = None
    synthetic_per_class: int = 0
    seeds: tuple[int, ...] = (42, 123, 456)
    total_steps: int = 1600
    eval_every_steps: int = 40
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    label_smoothing: float = 0.05
    bootstrap_seed: int = 42
    bootstrap_resamples: int = 1000
    evaluate_heldout_tests: bool = True


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_downstream_experiment(cfg: DownstreamEvalConfig) -> dict[str, Any]:
    """Exécute un protocole classifieur complet sur les 3 graines à budget de pas identique."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_dir = REPO_ROOT / "data" / "splits" / "v2"
    train_items = load_real_items(splits_dir / "train_reduced.csv")
    if cfg.synthetic_dir and cfg.synthetic_per_class > 0:
        syn_items = load_synthetic_items(Path(cfg.synthetic_dir), max_per_class=cfg.synthetic_per_class)
        train_items = train_items + syn_items

    val_items = load_real_items(splits_dir / "val.csv")
    test_items = load_real_items(splits_dir / "test.csv") if cfg.evaluate_heldout_tests else []
    pd_items = load_real_items(splits_dir / "plantdoc_external.csv") if cfg.evaluate_heldout_tests else []

    if cfg.use_classic_aug:
        train_tf = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=DEFAULT_NORM_MEAN, std=DEFAULT_NORM_STD),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=DEFAULT_NORM_MEAN, std=DEFAULT_NORM_STD),
            ]
        )

    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=DEFAULT_NORM_MEAN, std=DEFAULT_NORM_STD),
        ]
    )

    train_ds = MultiSourceLeafDataset(train_items, transform=train_tf)
    val_ds = MultiSourceLeafDataset(val_items, transform=eval_tf)
    test_ds = MultiSourceLeafDataset(test_items, transform=eval_tf) if test_items else None
    pd_ds = MultiSourceLeafDataset(pd_items, transform=eval_tf) if pd_items else None

    per_seed_results: list[dict[str, Any]] = []
    start_all = time.time()

    for seed in cfg.seeds:
        _seed_everything(seed)
        g = torch.Generator()
        g.manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False, generator=g)

        model = EvalDenseNet121(num_classes=len(CLASS_NAMES), dropout=cfg.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.total_steps)
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

        best_val_f1 = -1.0
        best_step = 0
        best_state: dict[str, Any] | None = None

        step = 0
        while step < cfg.total_steps:
            for imgs, targets in train_loader:
                if step >= cfg.total_steps:
                    break
                model.train()
                imgs = imgs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(imgs), targets)
                loss.backward()
                optimizer.step()
                scheduler.step()
                step += 1

                if step % cfg.eval_every_steps == 0 or step == cfg.total_steps:
                    y_val, p_val = predict_dataset(model, val_ds, device)
                    val_f1 = float(f1_score(y_val, p_val, average="macro", zero_division=0))
                    if val_f1 > best_val_f1:
                        best_val_f1 = val_f1
                        best_step = step
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        torch.save(
            {
                "arch": EvalDenseNet121.arch_name,
                "seed": seed,
                "best_step": best_step,
                "best_val_f1_macro": best_val_f1,
                "state_dict": best_state,
            },
            out_dir / f"best_eval_seed{seed}.pt",
        )

        y_val, p_val = predict_dataset(model, val_ds, device)
        seed_res: dict[str, Any] = {
            "seed": seed,
            "best_step": best_step,
            "val": compute_split_metrics(
                y_val, p_val, val_ds.group_ids,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            ),
        }

        if test_ds is not None:
            y_te, p_te = predict_dataset(model, test_ds, device)
            seed_res["plantvillage_test"] = compute_split_metrics(
                y_te, p_te, test_ds.group_ids,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            )

        if pd_ds is not None:
            y_pd, p_pd = predict_dataset(model, pd_ds, device)
            seed_res["plantdoc_external"] = compute_split_metrics(
                y_pd, p_pd, pd_ds.group_ids,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            )
            # Sous-ensemble officiel pd_split == "TEST"
            test_mask = np.asarray([sp == "TEST" for sp in pd_ds.pd_splits], dtype=bool)
            if np.any(test_mask):
                sub_groups = [g for g, keep in zip(pd_ds.group_ids, test_mask) if keep]
                seed_res["plantdoc_test_only"] = compute_split_metrics(
                    y_pd[test_mask], p_pd[test_mask], sub_groups,
                    bootstrap_resamples=cfg.bootstrap_resamples,
                    bootstrap_seed=cfg.bootstrap_seed,
                )

        per_seed_results.append(seed_res)
        pv_str = f" | PV_test F1={seed_res['plantvillage_test']['f1_macro']:.4f}" if "plantvillage_test" in seed_res else ""
        pd_str = f" | PD_ext F1={seed_res['plantdoc_external']['f1_macro']:.4f}" if "plantdoc_external" in seed_res else ""
        print(
            f"[{cfg.experiment_name} | seed={seed}] best_step={best_step} | val F1={best_val_f1:.4f}{pv_str}{pd_str}",
            flush=True,
        )

    def _agg(key: str) -> dict[str, Any] | None:
        if key not in per_seed_results[0]:
            return None
        f1s = [r[key]["f1_macro"] for r in per_seed_results]
        accs = [r[key]["accuracy"] for r in per_seed_results]
        precs = [r[key]["precision_macro"] for r in per_seed_results]
        recs = [r[key]["recall_macro"] for r in per_seed_results]
        ci_lows = [r[key]["bootstrap_f1_macro_95ci"]["ci95_low"] for r in per_seed_results]
        ci_highs = [r[key]["bootstrap_f1_macro_95ci"]["ci95_high"] for r in per_seed_results]
        return {
            "f1_macro_mean": float(np.mean(f1s)),
            "f1_macro_std": float(np.std(f1s)),
            "precision_macro_mean": float(np.mean(precs)),
            "recall_macro_mean": float(np.mean(recs)),
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "bootstrap_ci95_low_mean": float(np.mean(ci_lows)),
            "bootstrap_ci95_high_mean": float(np.mean(ci_highs)),
        }

    summary = {
        "experiment_name": cfg.experiment_name,
        "arch": EvalDenseNet121.arch_name,
        "n_train_total": len(train_items),
        "n_train_real": 500,
        "n_train_synthetic": len(train_items) - 500,
        "config": asdict(cfg),
        "aggregate": {
            "val": _agg("val"),
            "plantvillage_test": _agg("plantvillage_test"),
            "plantdoc_external": _agg("plantdoc_external"),
            "plantdoc_test_only": _agg("plantdoc_test_only"),
        },
        "per_seed": per_seed_results,
        "elapsed_sec": round(time.time() - start_all, 2),
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary
