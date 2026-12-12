"""Tests unitaires du socle Phase 3 (dataset StyleGAN2-ADA, garde-fou from-scratch, métriques)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.train_stylegan2ada import build_parser
from src.data.stylegan_dataset import CLASS_NAMES, CLASS_TO_ID, build_stylegan_dataset
from src.evaluation.classifier_eval import group_bootstrap_f1_macro
from src.models.classifiers import AuxResNet18, EvalDenseNet121
from src.training.metrics_eval import (
    compute_fid,
    compute_intra_class_diversity,
    compute_kid,
    compute_nn_train_distances,
)
from src.training.stylegan_trainer import save_labeled_class_grid, validate_no_external_pretrained


def test_validate_no_external_pretrained_blocks_urls_and_presets(tmp_path: Path) -> None:
    assert validate_no_external_pretrained(None) is None

    for forbidden in (
        "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl",
        "http://example.com/model.pt",
        "ffhq256",
        "celebahq256",
    ):
        with pytest.raises(ValueError, match="from-scratch"):
            validate_no_external_pretrained(forbidden)

    fake_pkl = tmp_path / "external.pkl"
    fake_pkl.write_bytes(b"not-pt")
    with pytest.raises(ValueError, match="training-state"):
        validate_no_external_pretrained(str(fake_pkl))

    valid_pt = tmp_path / "training-state-000040.pt"
    valid_pt.write_bytes(b"ok")
    assert validate_no_external_pretrained(str(valid_pt)) == valid_pt


def test_train_cli_defaults_respect_d07_and_d10() -> None:
    args = build_parser().parse_args(["--run-name", "unit_test_run"])
    assert args.allow_reference_fallback is False
    assert args.total_kimg == 1000
    assert args.snapshot_kimg == 40
    assert args.batch_size == 32
    assert args.seed == 42
    assert args.sample_seed == 42
    assert args.aug_mode == "ada"
    assert args.augpipe == "bgc"


def test_build_stylegan_dataset_creates_valid_64px_folder(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rows = ["path,class,source,group_id,group_source,sha256"]
    for idx, cls_name in enumerate(CLASS_NAMES):
        img_p = raw_dir / f"{cls_name}.jpg"
        Image.fromarray(np.full((128, 128, 3), idx * 40, dtype=np.uint8)).save(img_p)
        rows.append(f"raw/{cls_name}.jpg,{cls_name},plantvillage,g{idx},officiel,")

    csv_p = tmp_path / "split.csv"
    csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_ds"
    manifest = build_stylegan_dataset(
        csv_path=csv_p,
        output_dir=out_dir,
        repo_root=tmp_path,
        resolution=64,
        verify_sha256=False,
    )
    assert manifest["num_images"] == 5
    assert manifest["c_dim"] == 5
    assert manifest["resolution"] == 64

    ds_json = json.loads((out_dir / "dataset.json").read_text(encoding="utf-8"))
    labels = dict(ds_json["labels"])
    assert len(labels) == 5
    for rel_path, cls_id in labels.items():
        assert "\\" not in rel_path
        with Image.open(out_dir / rel_path) as im:
            assert im.size == (64, 64)
            assert im.mode == "RGB"
        assert cls_id in CLASS_TO_ID.values()


def test_metrics_math_sanity() -> None:
    rng = np.random.default_rng(42)
    real = rng.normal(loc=0.0, scale=1.0, size=(60, 32))
    same = real + rng.normal(scale=0.05, size=real.shape)
    far = rng.normal(loc=4.0, scale=1.0, size=(60, 32))

    fid_close = compute_fid(real, same)
    fid_far = compute_fid(real, far)
    assert fid_far > fid_close

    kid_close, _ = compute_kid(real, same, num_subsets=10, max_subset_size=30, seed=42)
    kid_far, _ = compute_kid(real, far, num_subsets=10, max_subset_size=30, seed=42)
    assert kid_far > kid_close

    nn = compute_nn_train_distances(real, real)
    assert nn["nn_train_cos_dist_mean"] == pytest.approx(0.0, abs=1e-6)

    labels = np.repeat(np.arange(len(CLASS_NAMES)), 12)
    div = compute_intra_class_diversity(real, labels)
    assert div["intra_class_cos_dist_mean"] > 0.0


def test_save_labeled_class_grid(tmp_path: Path) -> None:
    imgs = np.zeros((5 * 4, 3, 64, 64), dtype=np.float32)
    out = tmp_path / "grid.png"
    save_labeled_class_grid(imgs, out, num_classes=5, cols=4, header_text="test grid")
    assert out.is_file()
    with Image.open(out) as im:
        assert im.mode == "RGB"
        assert im.size[0] > 4 * 64
        assert im.size[1] > 5 * 64


def test_distinct_64px_classifiers_forward_and_features() -> None:
    x = torch.randn(2, 3, 64, 64)
    aux = AuxResNet18(num_classes=5).eval()
    ev = EvalDenseNet121(num_classes=5).eval()

    assert aux.arch_name != ev.arch_name
    assert type(aux) is not type(ev)

    with torch.no_grad():
        assert aux(x).shape == (2, 5)
        assert aux.extract_features(x).shape == (2, aux.feature_dim)
        assert ev(x).shape == (2, 5)
        assert ev.extract_features(x).shape == (2, ev.feature_dim)


def test_group_bootstrap_f1_macro_uses_group_ids() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    y_pred = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    gids = ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"]
    res = group_bootstrap_f1_macro(y_true, y_pred, gids, n_resamples=100, seed=42)
    assert res["n_groups"] == 5
    assert res["ci95_low"] == pytest.approx(1.0)
    assert res["ci95_high"] == pytest.approx(1.0)


