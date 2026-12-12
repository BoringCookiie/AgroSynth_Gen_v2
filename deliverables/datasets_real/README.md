# Datasets réels curatés (`64 × 64 px`, 5 classes tomate)

Ce dossier fournit directement les archives ZIP des jeux de données réels **après nettoyage, déduplication `pHash` et partitionnement par groupe de feuille (`leaf-map.json` + Union-Find)**, prêtes à l'inspection ou au rejeu immédiat sans téléchargement externe.

| Archive | Partition | Effectif | Groupes | Taille | Rôle strict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `plantvillage_train_reduced_64x64.zip` | $\mathcal{D}_{\text{train}}$ (`train_reduced.csv`) | `500` (`100`/classe) | — | `4,3 Mo` | Unique jeu réel d'entraînement (`AuxResNet18`, StyleGAN2-ADA, `EvalDenseNet121`). |
| `plantvillage_val_64x64.zip` | $\mathcal{D}_{\text{val}}$ (`val.csv`) | `240` (`48`/classe) | `60` (`12`/classe) | `2,1 Mo` | Sélection des checkpoints (`KID`/`FID`) et calibration des seuils du filtre **C** uniquement. |
| `plantvillage_test_64x64.zip` | $\mathcal{D}_{\text{test}}^{\text{PV}}$ (`test.csv`) | `772` | `190` (`38`/classe) | `6,7 Mo` | Test interne sanctuarisé (`0` fuite `pHash ≤ 6`). |
| `plantdoc_external_c1_64x64.zip` | $\mathcal{D}_{\text{ext}}^{\text{PD}}$ (`plantdoc_external.csv`) | `1 861` crops C1 | `458` groupes | `17,6 Mo` | Test externe terrain sanctuarisé (`0` fuite `PV ↔ PD` à `pHash ≤ 10`), incluant `42` images / `110` crops `TEST`. |

Pour reconstruire également les données brutes complètes (`256 × 256` PlantVillage + images brutes PlantDoc) et vérifier les empreintes SHA-256 : `python scripts/download_data.py`.
