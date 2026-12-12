"""Entraînement du classifieur auxiliaire (ResNet-18 adapté 64x64) pour Modèles B et C.

Règles strictes d'étanchéité :
- Entraîné **depuis zéro** uniquement sur ``data/splits/v2/train_reduced.csv`` (500 images).
- Sélection du meilleur epoch uniquement sur ``data/splits/v2/val.csv`` (240 images, F1 macro).
- Jamais évalué sur ``test.csv`` ni ``plantdoc_external.csv``.
- Gelé ensuite pour :
  - (B) perte légère de cohérence de classe dans le générateur StyleGAN2-ADA ;
  - (C) filtrage par confiance des images synthétiques avant injection.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.stylegan_dataset import CLASS_NAMES, CLASS_TO_ID, DEFAULT_RESOLUTION, load_split_rows
from src.models.classifiers import AuxResNet18

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("agrosynth.train_aux_classifier")

DEFAULT_NORM_MEAN = (0.5, 0.5, 0.5)
DEFAULT_NORM_STD = (0.5, 0.5, 0.5)


class SplitImageDataset(Dataset):
    """Dataset PyTorch générique lisant une partition figée CSV (sans dépendance à pandas)."""

    def __init__(
        self,
        csv_path: Path,
        *,
        repo_root: Path = REPO_ROOT,
        resolution: int = DEFAULT_RESOLUTION,
        transform: Any = None,
    ) -> None:
        self.rows = load_split_rows(csv_path)
        self.repo_root = repo_root
        self.resolution = resolution
        self.transform = transform

        # Préchargement en RAM (500/240 images 64x64 ≈ quelques Mo -> zéro latence disque)
        self.images: list[Image.Image] = []
        self.labels: list[int] = []
        for row in self.rows:
            p = repo_root / row["path"].strip()
            cls_name = row["class"].strip()
            if cls_name not in CLASS_TO_ID:
                raise ValueError(f"Classe inconnue : {cls_name!r}")
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if rgb.size != (resolution, resolution):
                    rgb = rgb.resize((resolution, resolution), Image.Resampling.LANCZOS)
                self.images.append(rgb.copy())
            self.labels.append(CLASS_TO_ID[cls_name])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = self.images[idx]
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = transforms.ToTensor()(img)
        return tensor, self.labels[idx]


@dataclass
class AuxClassifierConfig:
    out_dir: str
    train_csv: str = str(REPO_ROOT / "data" / "splits" / "v2" / "train_reduced.csv")
    val_csv: str = str(REPO_ROOT / "data" / "splits" / "v2" / "val.csv")
    epochs: int = 80
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    label_smoothing: float = 0.05
    seed: int = 42


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []
    total_loss = 0.0
    total_n = 0
    criterion = nn.CrossEntropyLoss()

    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(imgs)
        loss = criterion(logits, targets)
        total_loss += float(loss.item()) * imgs.shape[0]
        total_n += int(imgs.shape[0])
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    f1_macro = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    acc = float(np.mean(np.asarray(all_preds) == np.asarray(all_targets)))
    report = classification_report(
        all_targets,
        all_preds,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    return {
        "loss": total_loss / max(total_n, 1),
        "accuracy": acc,
        "f1_macro": f1_macro,
        "report": report,
    }


def train_aux_classifier(cfg: AuxClassifierConfig) -> dict[str, Any]:
    """Entraîne et sauvegarde le classifieur auxiliaire gelé (ResNet-18 64x64) sur train_reduced."""
    _seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    val_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=DEFAULT_NORM_MEAN, std=DEFAULT_NORM_STD),
        ]
    )

    train_ds = SplitImageDataset(Path(cfg.train_csv), transform=train_tf)
    val_ds = SplitImageDataset(Path(cfg.val_csv), transform=val_tf)

    g = torch.Generator()
    g.manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    model = AuxResNet18(num_classes=len(CLASS_NAMES), dropout=cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best_f1 = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            tr_loss += float(loss.item()) * imgs.shape[0]
            tr_correct += int((logits.argmax(dim=1) == targets).sum().item())
            tr_total += int(imgs.shape[0])

        scheduler.step()
        val_res = evaluate_classifier(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": tr_loss / max(tr_total, 1),
            "train_acc": tr_correct / max(tr_total, 1),
            "val_loss": val_res["loss"],
            "val_acc": val_res["accuracy"],
            "val_f1_macro": val_res["f1_macro"],
        }
        history.append(row)

        if val_res["f1_macro"] > best_f1:
            best_f1 = val_res["f1_macro"]
            best_epoch = epoch
            best_metrics = val_res
            torch.save(
                {
                    "arch": model.arch_name,
                    "num_classes": len(CLASS_NAMES),
                    "class_names": list(CLASS_NAMES),
                    "dropout": cfg.dropout,
                    "norm_mean": DEFAULT_NORM_MEAN,
                    "norm_std": DEFAULT_NORM_STD,
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "val_f1_macro": best_f1,
                    "val_accuracy": val_res["accuracy"],
                    "config": asdict(cfg),
                },
                out_dir / "best_aux_classifier.pt",
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
            print(
                f"epoch {epoch:3d}/{cfg.epochs} | tr_loss={row['train_loss']:.4f} tr_acc={row['train_acc']:.3f} | "
                f"val_loss={row['val_loss']:.4f} val_acc={row['val_acc']:.3f} val_f1={row['val_f1_macro']:.4f} "
                f"(best={best_f1:.4f} @ ep {best_epoch})",
                flush=True,
            )

    summary = {
        "arch": AuxResNet18.arch_name,
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_f1,
        "best_val_accuracy": best_metrics.get("accuracy"),
        "val_per_class_f1": {
            cls: best_metrics["report"][cls]["f1-score"] for cls in CLASS_NAMES if cls in best_metrics.get("report", {})
        },
        "elapsed_sec": round(time.time() - start_time, 2),
        "checkpoint_path": str(out_dir / "best_aux_classifier.pt"),
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
