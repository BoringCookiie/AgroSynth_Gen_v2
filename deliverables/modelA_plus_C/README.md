# Livrables Modèle A + C — StyleGAN2-ADA baseline (`760 kimg`) + filtrage calibré sur `val.csv`

Ce dossier contient les lots synthétiques **Modèle A + C** (filtrés par les 3 portes calibrées sur $\mathcal{D}_{\text{val}}$ : $\tau_{\text{conf}} = 0,90$, $\tau_{\text{nn}} = 0,00296$, $\tau_{\text{dup}} = 0,00217$) issus du générateur [modelA_best760_G_ema.pkl](../modelA/modelA_best760_G_ema.pkl), ainsi que son audit anti-mémorisation.

- **`samples_modelA_plus_C_best760_100perclass.zip`** (`4,9 Mo`) : `500` images synthétiques filtrées (`100`/classe, ratio `1:1`) — **meilleur score global sur `PlantDoc Externe` (`458` groupes) : `Macro-F1 = 0,2636 ± 0,0069` (`+4,55 pts` vs augmentation classique, $p < 0,001$ ; `TYLCV +21,55 pts`, $p < 0,001$)**.
- **`samples_modelA_plus_C_best760_200perclass.zip`** (`9,4 Mo`) : `1 000` images synthétiques filtrées (`200`/classe, ratio `2:1`).
- **`audit_metrics.json`** & **`generated_vs_nearest_real.png`** : `val_KID = 0,0312 ± 0,0031`, `val_FID = 97,15`, `0,0 %` quasi-doublons `pHash ≤ 6` avec $\mathcal{D}_{\text{train}}$, proximité intra-synthétique réduite de `29,8 % → 21,6 %`.
