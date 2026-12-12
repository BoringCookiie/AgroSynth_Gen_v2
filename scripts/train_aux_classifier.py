"""Point d'entrée CLI pour l'entraînement du classifieur auxiliaire gelé (ResNet-18 64x64).

Entraîné uniquement sur data/splits/v2/train_reduced.csv (500 images) et sélectionné sur val.csv.
Utilisé exclusivement pour Modèle B (perte de cohérence) et Modèle C (filtrage par confiance).

Usage :
  python scripts/train_aux_classifier.py --out-dir experiments/aux_resnet18_v2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.train_aux_classifier import AuxClassifierConfig, train_aux_classifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entraîne le classifieur auxiliaire ResNet-18 64x64 sur train_reduced.csv."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "aux_resnet18_v2",
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=REPO_ROOT / "data" / "splits" / "v2" / "train_reduced.csv",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        default=REPO_ROOT / "data" / "splits" / "v2" / "val.csv",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    cfg = AuxClassifierConfig(
        out_dir=str(args.out_dir),
        train_csv=str(args.train_csv),
        val_csv=str(args.val_csv),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
    )
    summary = train_aux_classifier(cfg)
    print(f"Classifieur auxiliaire prêt : {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
