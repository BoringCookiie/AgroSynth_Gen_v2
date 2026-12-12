# Livrables Modèle B & B+C — StyleGAN2-ADA conditionnel guidé par `AuxResNet18`

Ce dossier contient le générateur **Modèle B** entraîné **depuis zéro** (sans poids préentraînés) uniquement sur `data/splits/v2/train_reduced.csv` (`500` images réelles, `100` par classe, `64 × 64 px` RGB, `c_dim = 5`) avec perte auxiliaire de cohérence de classe (`AuxResNet18` gelé, $\lambda_{\text{aux}} = 0,1$, *warmup* `100 kimg`), ainsi que les lots d'images synthétiques brutes (**Modèle B**) et filtrées (**Modèle B+C**) et leurs audits anti-mémorisation.

---

## 1. Contenu du dossier

| Fichier | Description |
| :--- | :--- |
| `modelB_best840_G_ema.pkl` | Meilleur générateur `G_ema` (checkpoint **`840 kimg`**, sélectionné exclusivement sur `val.csv`). Directement utilisable avec `scripts/generate_samples.py` et `scripts/filter_samples.py`. |
| `samples_modelB_best840_100perclass.zip` | **500 images synthétiques Modèle B** (`100` / classe, ratio `1:1`) + `dataset.json` + `sample_grid.png` + `generation_manifest.json`. |
| `samples_modelB_best840_200perclass.zip` | **1 000 images synthétiques Modèle B** (`200` / classe, ratio `2:1`) + `dataset.json` + `sample_grid.png` + `generation_manifest.json`. |
| `samples_modelB_plus_C_best840_100perclass.zip` | **500 images synthétiques filtrées Modèle B+C** (`100` / classe, ratio `1:1`, seuils calibrés sur `val.csv` : $\tau_{\text{conf}} = 0,90$, $\tau_{\text{nn}} = 0,0030$, $\tau_{\text{dup}} = 0,0022$) + `dataset.json` + `filtering_manifest.json` + `val_threshold_calibration.json`. |
| `samples_modelB_plus_C_best840_200perclass.zip` | **1 000 images synthétiques filtrées Modèle B+C** (`200` / classe, ratio `2:1`) + `dataset.json` + `filtering_manifest.json` + `val_threshold_calibration.json`. |
| `fakes_000840.png` | Planche visuelle des 5 classes générées au meilleur checkpoint (`840 kimg`). |
| `generated_vs_nearest_real_modelB.png` | Planche anti-mémorisation **Modèle B** : 4 images synthétiques les plus proches de `train_reduced.csv` par classe. |
| `generated_vs_nearest_real_modelB_plus_C.png` | Planche anti-mémorisation **Modèle B+C** : 4 images synthétiques filtrées les plus proches de `train_reduced.csv` par classe. |
| `audit_metrics_modelB.json` | Métriques complètes d'audit **Modèle B** (`val_KID`, `val_FID`, distances NN, taux `pHash`, diversité intra-classe). |
| `audit_metrics_modelB_plus_C.json` | Métriques complètes d'audit **Modèle B+C** (après filtrage calibré sur `val.csv`). |

---

## 2. Protocole et résultats clés (sélection sur `val.csv` uniquement)

- **Architecture & budget strictement identiques au Modèle A** : StyleGAN2-ADA conditionnel (`c_dim = 5`, `64 × 64`, `fmaps = 0.5`, `mapping_layers = 2`, ADA `augpipe = bgc`, `ada_target = 0.6`, `batch_size = 32`, `lr = 0.0025`, `r1_gamma = 0.0256`, `seed = 42`, budget **`1 000 kimg`**).
- **Ajout Modèle B** : classifieur auxiliaire `AuxResNet18` (`64 × 64`, entraîné *from scratch* uniquement sur `train_reduced.csv`, `val_F1 = 0,9711`, puis **gelé**) injecté comme perte de cohérence de classe ($\lambda_{\text{aux}} = 0,1$, *warmup* `100 kimg`). Strictement étanche du classifieur d'évaluation finale (`EvalDenseNet121`).
- **Meilleur checkpoint** : **`840 kimg`** (sélectionné uniquement sur `val.csv`).

### Métriques de génération et contrôle anti-mémorisation (lots `100` / classe = `500` images)

| Métrique | Modèle A (`760 kimg`) | **Modèle B (`840 kimg`)** | **Modèle B+C (`840 kimg`, filtré)** |
| :--- | :---: | :---: | :---: |
| **`val_KID`** (↓) | `0,0319 ± 0,0030` | **`0,0263 ± 0,0029`** | `0,0297 ± 0,0044` |
| **`val_FID`** (↓) | `98,52` | **`85,82`** | `88,33` |
| **Quasi-doublons `syn → train_reduced` (`pHash ≤ 6`)** (↓) | `0,0 %` *(min = 8)* | **`0,0 %`** *(min = 8)* | **`0,0 %`** *(min = 8)* |
| **Distance cosinus Inception min. `syn → train_reduced`** (↑) | `0,0731` | `0,0703` | `0,0686` |
| **Diversité intra-classe moyenne (cosinus)** (↑) | `0,1302` | **`0,1401`** | `0,1354` |
| **Taux de proximité intra-synthétique (`cos < 0,03`)** (↓) | `29,8 %` | `21,6 %` | **`18,4 %`** |

### Performance applicative `EvalDenseNet121` (3 graines `[42, 123, 456]`, ratio `1:1`)

- **Modèle B (`1:1`)** : `PlantVillage Test F1 = 0,9605 ± 0,0037` | `PlantDoc Externe F1 = 0,2495 ± 0,0164` | `PlantDoc TEST F1 = 0,2854 ± 0,0200`.
- **Modèle B+C (`1:1`)** : **`PlantVillage Test F1 = 0,9630 ± 0,0069`** *(meilleur score global interne)* | `PlantDoc Externe F1 = 0,2496 ± 0,0088` | **`PlantDoc TEST F1 = 0,2907 ± 0,0103`** *(meilleur score global `PlantDoc TEST`)*.

Voir le rapport complet dans [`reports/phase3_results_and_ablation.md`](../../reports/phase3_results_and_ablation.md).
