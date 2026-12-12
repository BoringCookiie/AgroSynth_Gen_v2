"""Amélioration obligatoire 2 (Modèle C) : sélection et filtrage des images synthétiques.

Filtre les images générées avant injection dans le classifieur d'évaluation selon :
  1. Confiance du classifieur auxiliaire gelé (``AuxResNet18``) sur la classe cible >= tau_conf ;
  2. Distance cosinus minimale au plus proche voisin réel dans ``train_reduced.csv`` >= tau_nn
     (rejet anti-mémorisation / anti-recopie) ;
  3. Optionnellement, distance cosinus minimale aux images synthétiques déjà acceptées
     >= tau_dup (contrôle anti-duplication intra-synthétique).

Les seuils ``(tau_conf, tau_nn)`` sont calibrés **exclusivement sur ``val.csv``**
(distributions réelles de confiance sur ``val.csv`` et distances ``val.csv -> train_reduced.csv``),
sans jamais toucher à ``test.csv`` ni à ``plantdoc_external.csv``.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.stylegan_dataset import CLASS_NAMES, DEFAULT_RESOLUTION
from src.models.classifiers import AuxResNet18
from src.training.stylegan_trainer import save_labeled_class_grid
from src.training.train_aux_classifier import DEFAULT_NORM_MEAN, DEFAULT_NORM_STD, SplitImageDataset
from src.utils.native_ops import ensure_native_ops

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("agrosynth.sample_filtering")


def load_frozen_aux_classifier(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[AuxResNet18, tuple[float, float, float], tuple[float, float, float]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = AuxResNet18(
        num_classes=int(ckpt["num_classes"]),
        dropout=float(ckpt.get("dropout", 0.2)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval().requires_grad_(False).to(device)
    mean = tuple(ckpt.get("norm_mean", DEFAULT_NORM_MEAN))
    std = tuple(ckpt.get("norm_std", DEFAULT_NORM_STD))
    return model, mean, std


@torch.no_grad()
def _extract_aux_embeddings_and_probs(
    model: AuxResNet18,
    csv_path: Path,
    device: torch.device,
    norm_mean: tuple[float, float, float],
    norm_std: tuple[float, float, float],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ]
    )
    ds = SplitImageDataset(csv_path, resolution=DEFAULT_RESOLUTION, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    feats_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        feats = model.extract_features(imgs)
        logits = model.head(feats)
        probs = F.softmax(logits, dim=1)
        feats_list.append(F.normalize(feats, p=2, dim=1).cpu().numpy())
        probs_list.append(probs.cpu().numpy())
        labels_list.append(targets.numpy())

    return (
        np.concatenate(feats_list, axis=0),
        np.concatenate(probs_list, axis=0),
        np.concatenate(labels_list, axis=0),
    )


def calibrate_filtering_thresholds_on_val(
    aux_ckpt_path: Path,
    *,
    train_csv: Path = REPO_ROOT / "data" / "splits" / "v2" / "train_reduced.csv",
    val_csv: Path = REPO_ROOT / "data" / "splits" / "v2" / "val.csv",
    conf_quantile: float = 0.20,
    nn_quantile: float = 0.05,
    dup_quantile: float = 0.02,
    min_conf_floor: float = 0.50,
    max_conf_cap: float = 0.90,
) -> dict[str, Any]:
    """Calibre les seuils (tau_conf, tau_nn, tau_dup) strictement à partir de val.csv et train_reduced.csv.

    - ``tau_conf`` : quantile bas (ex. 20e percentile) de la confiance de ``AuxResNet18``
      sur les prédictions **correctes** de ``val.csv``, borné dans ``[min_conf_floor, max_conf_cap]``.
    - ``tau_nn`` : quantile bas (ex. 5e percentile) de la distance cosinus ``val -> train_reduced``
      (distance naturelle entre une feuille inédite de validation et son plus proche voisin train).
      Toute image générée plus proche du train que ``tau_nn`` est rejetée comme quasi-copie.
    - ``tau_dup`` : quantile très bas (ex. 2e percentile) de la distance cosinus intra-classe
      sur ``val.csv`` (rejet de quasi-doublons entre images synthétiques).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, norm_mean, norm_std = load_frozen_aux_classifier(aux_ckpt_path, device)

    train_feats, _, train_labels = _extract_aux_embeddings_and_probs(
        model, train_csv, device, norm_mean, norm_std
    )
    val_feats, val_probs, val_labels = _extract_aux_embeddings_and_probs(
        model, val_csv, device, norm_mean, norm_std
    )

    val_preds = np.argmax(val_probs, axis=1)
    correct_mask = val_preds == val_labels
    target_confs = val_probs[np.arange(len(val_labels)), val_labels]
    correct_confs = target_confs[correct_mask]
    if len(correct_confs) == 0:
        raise RuntimeError("Aucune prédiction correcte du classifieur auxiliaire sur val.csv.")

    raw_tau_conf = float(np.quantile(correct_confs, conf_quantile))
    tau_conf = float(np.clip(raw_tau_conf, min_conf_floor, max_conf_cap))

    # Distance cosinus val -> plus proche voisin réel dans train_reduced
    sim_val_train = val_feats @ train_feats.T
    nn_dist_val_train = np.clip(1.0 - np.max(sim_val_train, axis=1), 0.0, 2.0)
    tau_nn = float(np.quantile(nn_dist_val_train, nn_quantile))

    # Distance cosinus au plus proche voisin intra-classe dans val (pour seuil anti-doublon)
    intra_nn_dists: list[float] = []
    for cls_id in range(len(CLASS_NAMES)):
        sub = val_feats[val_labels == cls_id]
        if sub.shape[0] < 2:
            continue
        sim = sub @ sub.T
        np.fill_diagonal(sim, -2.0)
        d = np.clip(1.0 - np.max(sim, axis=1), 0.0, 2.0)
        intra_nn_dists.extend(d.tolist())
    tau_dup = float(np.quantile(intra_nn_dists, dup_quantile)) if intra_nn_dists else tau_nn * 0.5

    return {
        "aux_ckpt_path": str(aux_ckpt_path),
        "val_accuracy": float(np.mean(correct_mask)),
        "conf_quantile": conf_quantile,
        "nn_quantile": nn_quantile,
        "dup_quantile": dup_quantile,
        "raw_tau_conf": raw_tau_conf,
        "tau_conf": tau_conf,
        "tau_nn": tau_nn,
        "tau_dup": tau_dup,
        "val_target_conf_stats": {
            "mean": float(np.mean(target_confs)),
            "median": float(np.median(target_confs)),
            "p20_correct": raw_tau_conf,
        },
        "val_to_train_nn_dist_stats": {
            "mean": float(np.mean(nn_dist_val_train)),
            "median": float(np.median(nn_dist_val_train)),
            "p05": tau_nn,
            "min": float(np.min(nn_dist_val_train)),
        },
    }


@torch.no_grad()
def generate_filtered_samples(
    snapshot_pkl: Path,
    aux_ckpt_path: Path,
    out_dir: Path,
    *,
    per_class: int = 100,
    tau_conf: float,
    tau_nn: float,
    tau_dup: float = 0.0,
    truncation_psi: float = 1.0,
    batch_size: int = 64,
    max_candidates_per_class: int = 5000,
    seed: int = 42,
    train_csv: Path = REPO_ROOT / "data" / "splits" / "v2" / "train_reduced.csv",
    grid_cols: int = 8,
    native_ops_config: Path | None = None,
    allow_reference_fallback: bool = False,
) -> dict[str, Any]:
    """Génère et filtre jusqu'à obtenir ``per_class`` images acceptées par classe (Modèle C)."""
    ops_report = ensure_native_ops(
        config_path=native_ops_config,
        allow_reference_fallback=allow_reference_fallback,
        logger=LOGGER,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA requis pour la génération filtrée StyleGAN2-ADA.")

    device = torch.device("cuda", 0)
    with snapshot_pkl.open("rb") as f:
        snap = pickle.load(f)
    G_ema = snap["G_ema"].eval().requires_grad_(False).to(device)

    aux_model, norm_mean, norm_std = load_frozen_aux_classifier(aux_ckpt_path, device)
    mean_t = torch.tensor(norm_mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(norm_std, device=device).view(1, 3, 1, 1)

    train_feats_np, _, _ = _extract_aux_embeddings_and_probs(
        aux_model, train_csv, device, norm_mean, norm_std
    )
    train_feats_t = torch.from_numpy(train_feats_np).to(device)

    c_dim = int(G_ema.c_dim)
    z_dim = int(G_ema.z_dim)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    labels_entries: list[list[Any]] = []
    grid_images: list[np.ndarray] = []
    per_class_stats: dict[str, dict[str, Any]] = {}

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        cls_dir_name = f"{cls_id:02d}_{cls_name}"
        cls_dir = out_dir / cls_dir_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        accepted_imgs: list[np.ndarray] = []
        accepted_feats: list[np.ndarray] = []
        accepted_confs: list[float] = []
        accepted_nn_dists: list[float] = []

        n_tried = 0
        rej_conf = 0
        rej_nn = 0
        rej_dup = 0

        while len(accepted_imgs) < per_class and n_tried < max_candidates_per_class:
            cur_b = min(batch_size, max_candidates_per_class - n_tried)
            z_np = rng.standard_normal((cur_b, z_dim)).astype(np.float32)
            c_oh = np.zeros((cur_b, c_dim), dtype=np.float32)
            c_oh[:, cls_id] = 1.0

            z_b = torch.from_numpy(z_np).to(device)
            c_b = torch.from_numpy(c_oh).to(device)
            imgs = G_ema(z=z_b, c=c_b, truncation_psi=truncation_psi, noise_mode="const")
            imgs_01 = ((imgs.to(torch.float32) + 1.0) * 0.5).clamp(0.0, 1.0)
            imgs_norm = (imgs_01 - mean_t) / std_t

            raw_feats = aux_model.extract_features(imgs_norm)
            feats = F.normalize(raw_feats, p=2, dim=1)
            logits = aux_model.head(raw_feats)
            probs = F.softmax(logits, dim=1)
            cls_probs = probs[:, cls_id].cpu().numpy()
            pred_cls = probs.argmax(dim=1).cpu().numpy()

            # Distance cosinus au plus proche voisin réel dans train_reduced
            max_sim_train = (feats @ train_feats_t.T).max(dim=1).values.cpu().numpy()
            nn_dists = np.clip(1.0 - max_sim_train, 0.0, 2.0)

            feats_np = feats.cpu().numpy()
            imgs_np = imgs.to(torch.float32).cpu().numpy()

            for i in range(cur_b):
                if len(accepted_imgs) >= per_class:
                    break
                n_tried += 1
                if int(pred_cls[i]) != cls_id or float(cls_probs[i]) < tau_conf:
                    rej_conf += 1
                    continue
                if float(nn_dists[i]) < tau_nn:
                    rej_nn += 1
                    continue
                if tau_dup > 0.0 and accepted_feats:
                    acc_mat = np.stack(accepted_feats, axis=0)
                    max_sim_syn = float(np.max(acc_mat @ feats_np[i]))
                    if (1.0 - max_sim_syn) < tau_dup:
                        rej_dup += 1
                        continue

                accepted_imgs.append(imgs_np[i])
                accepted_feats.append(feats_np[i])
                accepted_confs.append(float(cls_probs[i]))
                accepted_nn_dists.append(float(nn_dists[i]))

        for idx, img_chw in enumerate(accepted_imgs):
            arr = np.rint((img_chw + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            hwc = arr.transpose(1, 2, 0)
            fname = f"syn_filt_{cls_name}_{idx:05d}.png"
            Image.fromarray(hwc, mode="RGB").save(cls_dir / fname, format="PNG")
            labels_entries.append([f"{cls_dir_name}/{fname}", cls_id])

        if len(accepted_imgs) >= grid_cols:
            grid_images.append(np.stack(accepted_imgs[:grid_cols], axis=0))

        per_class_stats[cls_name] = {
            "requested": per_class,
            "accepted": len(accepted_imgs),
            "tried": n_tried,
            "acceptance_rate": round(len(accepted_imgs) / max(n_tried, 1), 4),
            "rejected_conf": rej_conf,
            "rejected_nn_train": rej_nn,
            "rejected_dup_syn": rej_dup,
            "mean_conf_accepted": round(float(np.mean(accepted_confs)), 4) if accepted_confs else 0.0,
            "mean_nn_dist_accepted": round(float(np.mean(accepted_nn_dists)), 4) if accepted_nn_dists else 0.0,
        }

    (out_dir / "dataset.json").write_text(
        json.dumps({"labels": labels_entries}, indent=2),
        encoding="utf-8",
    )

    if len(grid_images) == c_dim:
        save_labeled_class_grid(
            np.concatenate(grid_images, axis=0),
            out_dir / "filtered_grid.png",
            num_classes=c_dim,
            cols=grid_cols,
            drange=(-1.0, 1.0),
            header_text=f"Filtered (Model C) | tau_conf={tau_conf:.2f} tau_nn={tau_nn:.3f}",
        )

    summary = {
        "snapshot_pkl": str(snapshot_pkl),
        "aux_ckpt_path": str(aux_ckpt_path),
        "out_dir": str(out_dir),
        "per_class": per_class,
        "total_accepted": len(labels_entries),
        "tau_conf": tau_conf,
        "tau_nn": tau_nn,
        "tau_dup": tau_dup,
        "truncation_psi": truncation_psi,
        "seed": seed,
        "ops_mode": ops_report["mode"],
        "per_class_stats": per_class_stats,
    }
    (out_dir / "filtering_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary
