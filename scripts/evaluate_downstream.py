"""Point d'entrée CLI pour l'évaluation applicative (EvalDenseNet121, 3 graines, bootstrap group_id).

Exemples :
  # Baseline réel seul
  python scripts/evaluate_downstream.py --name real_only --out-dir experiments/eval/real_only

  # Baseline réel + augmentations classiques
  python scripts/evaluate_downstream.py --name real_classic_aug --classic-aug --out-dir experiments/eval/real_classic_aug

  # Réel + synthétique (ratio 1:1 = 100/classe ou 2:1 = 200/classe)
  python scripts/evaluate_downstream.py --name modelA_r1 --syn-dir experiments/modelA_baseline/samples_100 --syn-per-class 100 --out-dir experiments/eval/modelA_r1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.classifier_eval import DownstreamEvalConfig, run_downstream_experiment

DEFAULT_SEEDS_YAML = REPO_ROOT / "configs" / "seeds.yaml"


def _load_eval_seeds() -> tuple[tuple[int, ...], int, int]:
    if DEFAULT_SEEDS_YAML.is_file():
        data = yaml.safe_load(DEFAULT_SEEDS_YAML.read_text(encoding="utf-8")) or {}
        cls_seeds = tuple(int(s) for s in (data.get("classifier", {}).get("seeds") or [42, 123, 456]))
        ev = data.get("evaluation") or {}
        return cls_seeds, int(ev.get("bootstrap_seed", 42)), int(ev.get("bootstrap_resamples", 1000))
    return (42, 123, 456), 42, 1000


def build_parser() -> argparse.ArgumentParser:
    cls_seeds, boot_seed, boot_n = _load_eval_seeds()
    parser = argparse.ArgumentParser(
        description="Entraîne EvalDenseNet121 sur 3 graines et évalue sur PlantVillage test + PlantDoc externe."
    )
    parser.add_argument("--name", type=str, required=True, help="Nom de la condition expérimentale.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Dossier de sortie des checkpoints et JSON.")
    parser.add_argument("--classic-aug", action="store_true", default=False, help="Active les augmentations classiques.")
    parser.add_argument("--syn-dir", type=Path, default=None, help="Dossier d'images synthétiques contenant dataset.json.")
    parser.add_argument("--syn-per-class", type=int, default=0, help="Nombre d'images synthétiques injectées par classe.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(cls_seeds))
    parser.add_argument("--total-steps", type=int, default=1600, help="Budget fixe de pas d'optimisation (défaut: 1600).")
    parser.add_argument("--eval-every-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--bootstrap-seed", type=int, default=boot_seed)
    parser.add_argument("--bootstrap-resamples", type=int, default=boot_n)
    parser.add_argument("--val-only", action="store_true", default=False, help="Évalue uniquement sur val.csv (ne touche pas aux tests).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = DownstreamEvalConfig(
        experiment_name=args.name,
        out_dir=str(args.out_dir),
        use_classic_aug=args.classic_aug,
        synthetic_dir=str(args.syn_dir) if args.syn_dir else None,
        synthetic_per_class=args.syn_per_class,
        seeds=tuple(args.seeds),
        total_steps=args.total_steps,
        eval_every_steps=args.eval_every_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_resamples=args.bootstrap_resamples,
        evaluate_heldout_tests=not args.val_only,
    )
    summary = run_downstream_experiment(cfg)
    print("\n=== Résumé agrégé (3 graines) ===", flush=True)
    for split_key, agg in summary["aggregate"].items():
        if agg is None:
            continue
        print(
            f"  {split_key:20s}: F1_macro={agg['f1_macro_mean']:.4f} ± {agg['f1_macro_std']:.4f} "
            f"(IC95 boot [{agg['bootstrap_ci95_low_mean']:.4f}, {agg['bootstrap_ci95_high_mean']:.4f}]) | "
            f"Prec={agg['precision_macro_mean']:.4f} | Rec={agg['recall_macro_mean']:.4f} | "
            f"Acc={agg['accuracy_mean']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
