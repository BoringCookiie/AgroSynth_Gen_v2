"""Point d'entrée CLI pour l'Amélioration 2 (Modèle C) : calibrage sur val.csv et filtrage.

Usage :
  python scripts/filter_samples.py \
      --snapshot experiments/modelA_baseline/checkpoints/best-snapshot.pkl \
      --aux-ckpt experiments/aux_resnet18_v2/best_aux_classifier.pt \
      --out-dir experiments/modelA_plus_C/samples_100 \
      --per-class 100 --allow-reference-fallback
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.sample_filtering import (
    calibrate_filtering_thresholds_on_val,
    generate_filtered_samples,
)
from src.utils.native_ops import add_native_ops_cli_args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibre les seuils (tau_conf, tau_nn) sur val.csv et génère des images filtrées (Modèle C)."
    )
    parser.add_argument("--snapshot", type=Path, required=True, help="Snapshot StyleGAN2-ADA (.pkl).")
    parser.add_argument("--aux-ckpt", type=Path, required=True, help="Checkpoint AuxResNet18 gelé (.pt).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Dossier de sortie des images filtrées.")
    parser.add_argument("--per-class", type=int, default=100, help="Nombre d'images acceptées par classe.")
    parser.add_argument("--tau-conf", type=float, default=None, help="Seuil confiance explicite (sinon calibré sur val.csv).")
    parser.add_argument("--tau-nn", type=float, default=None, help="Seuil distance NN train explicite (sinon calibré sur val.csv).")
    parser.add_argument("--tau-dup", type=float, default=None, help="Seuil anti-doublon intra-synthétique (sinon calibré sur val.csv).")
    parser.add_argument("--conf-quantile", type=float, default=0.20)
    parser.add_argument("--nn-quantile", type=float, default=0.05)
    parser.add_argument("--dup-quantile", type=float, default=0.02)
    parser.add_argument("--truncation-psi", type=float, default=1.0)
    parser.add_argument("--max-candidates-per-class", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    add_native_ops_cli_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    calib = calibrate_filtering_thresholds_on_val(
        args.aux_ckpt,
        conf_quantile=args.conf_quantile,
        nn_quantile=args.nn_quantile,
        dup_quantile=args.dup_quantile,
    )
    tau_conf = args.tau_conf if args.tau_conf is not None else calib["tau_conf"]
    tau_nn = args.tau_nn if args.tau_nn is not None else calib["tau_nn"]
    tau_dup = args.tau_dup if args.tau_dup is not None else calib["tau_dup"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "val_threshold_calibration.json").write_text(
        json.dumps(calib, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[Calibrage val.csv] tau_conf={tau_conf:.4f} | tau_nn={tau_nn:.4f} | tau_dup={tau_dup:.4f}",
        flush=True,
    )

    summary = generate_filtered_samples(
        snapshot_pkl=args.snapshot,
        aux_ckpt_path=args.aux_ckpt,
        out_dir=args.out_dir,
        per_class=args.per_class,
        tau_conf=tau_conf,
        tau_nn=tau_nn,
        tau_dup=tau_dup,
        truncation_psi=args.truncation_psi,
        max_candidates_per_class=args.max_candidates_per_class,
        seed=args.seed,
        native_ops_config=args.native_ops_config,
        allow_reference_fallback=args.allow_reference_fallback,
    )
    print(f"Filtrage terminé : {summary['total_accepted']} images acceptées -> {args.out_dir}", flush=True)
    for cls_name, st in summary["per_class_stats"].items():
        print(
            f"  - {cls_name:18s}: {st['accepted']}/{st['requested']} "
            f"(accept={st['acceptance_rate']*100:5.1f}%, rej_conf={st['rejected_conf']}, "
            f"rej_nn={st['rejected_nn_train']}, rej_dup={st['rejected_dup_syn']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
