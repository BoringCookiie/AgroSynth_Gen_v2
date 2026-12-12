# Rapport final Phase 3 — Génération conditionnelle StyleGAN2-ADA, étude d'ablation (A / B / C) et évaluation applicative

> **Périmètre & étanchéité** : Tous les modèles génératifs (`Modèle A`, `Modèle B`), le classifieur auxiliaire (`AuxResNet18`) et les 30 classifieurs d'évaluation (`EvalDenseNet121`, 10 conditions × 3 graines `[42, 123, 456]`) ont été entraînés **100 % depuis zéro (*from scratch*, zéro poids préentraînés)** exclusivement sur **`data/splits/v2/train_reduced.csv`** (`500` images réelles, `100` par classe, `64 × 64 px`). Les sélections de checkpoints (`760 kimg` pour A, `840 kimg` pour B), la calibration des seuils de filtrage (composante **C**) et le choix des meilleurs pas d'évaluation reposent **uniquement sur `data/splits/v2/val.csv`** (`240` images). Les jeux **`test.csv`** (`772` images / `190` groupes) et **`plantdoc_external.csv`** (`1 861` recadrages / `458` groupes) sont restés strictement sanctuarisés jusqu'à l'évaluation finale unique.

---

## 1. Synthèse exécutive

| Question scientifique | Réponse chiffrée |
| :--- | :--- |
| **Le générateur *from scratch* converge-t-il sur 500 images (5 classes) sans mémorisation ?** | **Oui.** `0,0 %` de quasi-doublons `syn → train_reduced` (`pHash ≤ 6`, Hamming min. = `8`) pour A, A+C, B et B+C ; probabilité ADA stable (`p ≈ 0,25–0,31`, très loin du seuil de saturation `0,85`). |
| **La perte auxiliaire `AuxResNet18` (Modèle B) améliore-t-elle la qualité générative à budget identique (`1 000 kimg`) ?** | **Oui, nettement.** `val_KID` passe de `0,0319` → **`0,0263`** (`-17,7 %`), `val_FID` de `98,52` → **`85,82`** (`-12,9 %`), diversité intra-classe de `0,1302` → **`0,1401`** (`+7,6 %`), et proximité intra-synthétique (`cos < 0,03`) de `29,8 %` → **`21,6 %`**. |
| **Les images synthétiques améliorent-elles le classifieur en interne (`PlantVillage test`) ?** | **Oui avec B+C (1:1).** **`modelB_plus_C_r1`** atteint **`F1 = 0,9630 ± 0,0069`** (devant `real_only = 0,9552` : **`+0,78 pt`**, et devant `real_classic_aug = 0,9605` : **`+0,25 pt`**), en réduisant spécifiquement la confusion `early_blight ↔ late_blight` (`+1,9` à `+2,1 pts` F1). À l'inverse, **Modèle A seul** dégrade légèrement l'interne (`0,9487`). |
| **Les images synthétiques améliorent-elles la robustesse hors domaine (`PlantDoc externe`) ?** | **Oui, sur toutes les variantes génératives (8/8 conditions battent les deux baselines réelles !)** Sur `PlantDoc` complet (`458` groupes), **`modelA_plus_C_r1`** culmine à **`0,2636 ± 0,0069`** (**`+4,56 pts`** vs `real_only = 0,2180`, **`+4,54 pts`** vs `real_classic_aug = 0,2182`) ; sur `PlantDoc TEST` officiel (`42` images), **`modelB_plus_C_r1`** atteint le record **`0,2907 ± 0,0103`** (**`+6,67 pts`** vs `real_only`). Les augmentations classiques seules n'apportent aucun gain hors domaine (`0,2180 → 0,2182`). |
| **Quel est le meilleur ratio synthétique / réel ?** | **Le ratio `1:1` (`100` synthétiques/classe) domine systématiquement le ratio `2:1` (`200`/classe)** sur les 4 variantes (`A`, `A+C`, `B`, `B+C`) en externe, et sur `B` / `B+C` en interne : au-delà de `1:1` sur un socle de `100` réelles/classe, le sur-échantillonnage synthétique dilue le signal réel. |

---

## 2. Protocole expérimental complet (résumé `D10`)

- **Matériel & opérateurs (`D07`)** : NVIDIA GeForce RTX 3060 (12 Go VRAM), Windows Smart App Control actif (`On`) → mode repli homogène tout-`ref` explicite (`--allow-reference-fallback`), FP16, `batch_size = 32`, `64 × 64 px` RGB, `c_dim = 5`.
- **Générateur Modèle A (*baseline*)** : StyleGAN2-ADA conditionnel (`fmaps = 0.5`, `mapping_layers = 2`, ADA `bgc`, `ada_target = 0.6`, `lr = 0.0025`, `r1_gamma = 0.0256`, `seed = 42`), budget **`1 000 kimg`** (`2 000` passages sur `500` réelles, `7 h 11 min`), checkpoints & validation tous les `40 kimg`. Meilleur checkpoint sur `val.csv` : **`760 kimg`**.
- **Classifieur auxiliaire $C_{\text{aux}}$ (`AuxResNet18`)** : ResNet-18 adapté `64 × 64` (stem `3×3`, sans `MaxPool2d`), entraîné *from scratch* uniquement sur `train_reduced.csv` (`129 s`, meilleur epoch `68`, **`val_F1 = 0,9711`**, `val_Acc = 97,08 %`), puis **gelé**.
- **Générateur Modèle B (`+ AuxResNet18`)** : configuration strictement identique au Modèle A (même budget **`1 000 kimg`**, `10 h 24 min`, même graine `42`), avec ajout de la perte auxiliaire de cohérence de classe sur les images générées ($\lambda_{\text{aux}} = 0,1$, *warmup* linéaire `100 kimg`). Meilleur checkpoint sur `val.csv` : **`840 kimg`**.
- **Filtrage post-génération (composante C)** : seuils calibrés **exclusivement sur `val.csv`** dans l'espace d'embeddings gelés de `AuxResNet18` :
  - Confiance de classe cible : $\tau_{\text{conf}} = \min(0,90,\, q_{20\%}^{\text{val}}) = \mathbf{0,9000}$ ;
  - Garde-fou anti-mémorisation (distance cosinus au plus proche voisin réel dans `train_reduced.csv`) : $\tau_{\text{nn}} = q_{5\%}^{\text{val}\to\text{train}} = \mathbf{0,00296}$ ;
  - Garde-fou anti-doublon intra-synthétique : $\tau_{\text{dup}} = q_{2\%}^{\text{val}\to\text{train}} = \mathbf{0,00217}$.
- **Évaluation applicative (`EvalDenseNet121`)** : DenseNet-121 adapté `64 × 64` (famille d'architecture strictement distincte de `AuxResNet18`), entraîné *from scratch* à **budget fixe identique de `1 600` pas d'optimisation** (`batch_size = 32`, `AdamW`, `lr = 1e-3`, `weight_decay = 1e-4`, `dropout = 0.2`, `label_smoothing = 0.05`, évaluation `val.csv` tous les `40` pas), répété sur **3 graines indépendantes `[42, 123, 456]`** (`10` conditions = `30` entraînements). IC 95 % calculés par **bootstrap `1 000` tirages (`seed = 42`) strictement par `group_id`**.

---

## 3. Qualité générative, dynamique d'entraînement et audit anti-mémorisation

![Courbes d'entraînement Modèle A vs Modèle B](phase3_figures/fig1_generator_training_curves.png)

### Comparaison des 4 pools génératifs (lots `100` / classe = `500` images, audit sur `val.csv` & `train_reduced.csv`)

| Variante | Checkpoint (`val.csv`) | `val_KID` (↓) | `val_FID` (↓) | `pHash ≤ 6` `syn→train` (↓) | Hamming min `syn→train` (↑) | Dist. cosinus NN `syn→train` moy / min (↑) | Diversité intra-classe moy (↑) | Prox. intra-syn `cos < 0,03` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Modèle A** (*baseline*) | `760 kimg` | `0,0319 ± 0,0030` | `98,52` | **`0,0 %`** | `8` | `0,1448` / `0,0731` | `0,1302` | `29,8 %` |
| **Modèle A + C** *(filtré)* | `760 kimg` | `0,0312 ± 0,0031` | `97,15` | **`0,0 %`** | `8` | **`0,1463`** / `0,0731` | `0,1367` | `21,6 %` |
| **Modèle B** (`+ AuxResNet18`) | `840 kimg` | **`0,0263 ± 0,0029`** | **`85,82`** | **`0,0 %`** | `8` | `0,1372` / `0,0703` | **`0,1401`** | `21,6 %` |
| **Modèle B + C** *(filtré)* | `840 kimg` | `0,0297 ± 0,0044` | `88,33` | **`0,0 %`** | `8` | `0,1376` / `0,0686` | `0,1354` | **`18,4 %`** |

**Observations clés :**
1. **Absence de mémorisation confirmée** : sur les 4 variantes, aucune image générée n'est à distance `pHash ≤ 6` d'une image de `train_reduced.csv` (distance minimale = `8`, distance cosinus Inception minimale `0,069–0,073`). Les planches « Généré vs Plus proche voisin réel » sont archivées dans [`audit_nn_modelA_760.png`](phase3_figures/audit_nn_modelA_760.png), [`audit_nn_modelB_840.png`](phase3_figures/audit_nn_modelB_840.png) et [`audit_nn_modelB_plus_C_840.png`](phase3_figures/audit_nn_modelB_plus_C_840.png).
2. **Impact du filtrage C par classe** : sur `early_blight` et `late_blight`, les rejets sont surtout liés à la **confiance de classe** (élimination des lésions ambiguës, taux d'acceptation `57–88 %`) ; sur `healthy` et `tylcv` (classes visuellement plus homogènes dans PlantVillage), le filtre rejette surtout la **redondance intra-synthétique** (taux d'acceptation `2,3–21,9 %` sur `healthy`), réduisant la proximité intra-synthétique (`cos < 0,03`) de `29,8 % → 21,6 %` (A→A+C) et `21,6 % → 18,4 %` (B→B+C).

![Comparaison visuelle par classe](phase3_figures/fig5_visual_comparison_AB_C.png)

---

## 4. Résultats complets d'évaluation applicative (10 conditions, `EvalDenseNet121`)

![Comparaison des 10 conditions sur les 3 splits](phase3_figures/fig2_downstream_comparison.png)

### Tableau comparatif principal (F1 macro moyen ± écart-type sur 3 graines `[42, 123, 456]`, IC 95 % bootstrap par `group_id`)

| # | Condition | $N_{\text{train}}$ (réel + syn) | `val.csv` (`240` img) | **`PlantVillage Test`** (`772` img / `190` gr) | **`PlantDoc Externe`** (`1 861` crops / `458` gr) | **`PlantDoc TEST` seul** (`110` crops / `42` img) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `real_only` *(baseline)* | `500` (`500+0`) | `0,9735 ± 0,0052` | `0,9552 ± 0,0115` `[0,9361, 0,9717]` | `0,2180 ± 0,0091` `[0,1824, 0,2528]` | `0,2240 ± 0,0215` `[0,1103, 0,3247]` |
| 2 | `real_classic_aug` *(baseline aug.)* | `500` (`500+0`) | **`0,9806 ± 0,0019`** | `0,9605 ± 0,0027` `[0,9413, 0,9773]` | `0,2182 ± 0,0067` `[0,1839, 0,2514]` | `0,2213 ± 0,0243` `[0,1140, 0,3175]` |
| 3 | `modelA_r1` *(1:1)* | `1 000` (`500+500`) | `0,9724 ± 0,0038` | `0,9487 ± 0,0150` `[0,9270, 0,9678]` | `0,2561 ± 0,0195` `[0,2214, 0,2884]` | `0,2280 ± 0,0228` `[0,1192, 0,3238]` |
| 4 | `modelA_r2` *(2:1)* | `1 500` (`500+1 000`) | `0,9631 ± 0,0031` | `0,9462 ± 0,0078` `[0,9237, 0,9656]` | `0,2340 ± 0,0261` `[0,2007, 0,2666]` | `0,2292 ± 0,0160` `[0,1046, 0,3228]` |
| 5 | `modelA_plus_C_r1` *(1:1)* | `1 000` (`500+500`) | `0,9698 ± 0,0018` | `0,9538 ± 0,0028` `[0,9338, 0,9712]` | **`0,2636 ± 0,0069`** `[0,2306, 0,2957]` | `0,2715 ± 0,0206` `[0,1603, 0,3695]` |
| 6 | `modelA_plus_C_r2` *(2:1)* | `1 500` (`500+1 000`) | `0,9671 ± 0,0002` | `0,9544 ± 0,0030` `[0,9359, 0,9714]` | `0,2510 ± 0,0063` `[0,2194, 0,2823]` | `0,2266 ± 0,0137` `[0,1165, 0,3273]` |
| 7 | `modelB_r1` *(1:1)* | `1 000` (`500+500`) | `0,9666 ± 0,0033` | `0,9605 ± 0,0037` `[0,9428, 0,9756]` | `0,2495 ± 0,0164` `[0,2155, 0,2817]` | `0,2854 ± 0,0200` `[0,1703, 0,3928]` |
| 8 | `modelB_r2` *(2:1)* | `1 500` (`500+1 000`) | `0,9750 ± 0,0059` | `0,9578 ± 0,0080` `[0,9395, 0,9741]` | `0,2407 ± 0,0143` `[0,2082, 0,2723]` | `0,2588 ± 0,0294` `[0,1423, 0,3592]` |
| 9 | **`modelB_plus_C_r1`** *(1:1)* | `1 000` (`500+500`) | `0,9709 ± 0,0001` | **`0,9630 ± 0,0069`** `[0,9465, 0,9778]` | `0,2496 ± 0,0088` `[0,2174, 0,2810]` | **`0,2907 ± 0,0103`** `[0,1729, 0,3977]` |
| 10 | `modelB_plus_C_r2` *(2:1)* | `1 500` (`500+1 000`) | `0,9672 ± 0,0131` | `0,9541 ± 0,0041` `[0,9331, 0,9718]` | `0,2302 ± 0,0088` `[0,1995, 0,2601]` | `0,2558 ± 0,0235` `[0,1378, 0,3595]` |

---

## 5. Étude d'ablation A / B / C et effet du ratio (`1:1` vs `2:1`)

### Tableau des deltas ($\Delta$ F1 macro en points) au ratio optimal `1:1`

| Transition (ablation) | $\Delta$ `PlantVillage Test` | $\Delta$ `PlantDoc Externe` | $\Delta$ `PlantDoc TEST` | Interprétation |
| :--- | :---: | :---: | :---: | :--- |
| **`real_only` → `real_classic_aug`** | `+0,53 pt` | `+0,02 pt` | `-0,27 pt` | Les augmentations classiques aident uniquement en interne (stabilité + précision), effet nul hors domaine. |
| **`real_only` → `Modèle A (1:1)`** | `-0,65 pt` | **`+3,81 pts`** | `+0,40 pt` | Sans guidage de classe, A introduit du bruit d'étiquette qui pénalise l'interne, mais diversifie déjà le domaine (`TYLCV` externe `+15,8 pts`). |
| **Effet de `+C` sur A** (`A → A+C`, `1:1`) | **`+0,51 pt`** *(std `0,0150 → 0,0028`)* | **`+0,75 pt`** *(std `0,0195 → 0,0069`)* | **`+4,35 pts`** | Le filtrage `C` corrige quasi totalement le bruit d'étiquette de A, divise l'écart-type par `3–5`, et obtient le record sur `PlantDoc` complet (`0,2636`). |
| **Effet de `+B` seul** (`A → B`, `1:1`) | **`+1,18 pts`** (`0,9487 → 0,9605`) | `-0,66 pt` | **`+5,74 pts`** (`0,2280 → 0,2854`) | La perte auxiliaire `AuxResNet18` élimine la pénalité interne de A (égale `real_classic_aug`) et booste fortement `PlantDoc TEST`. |
| **Effet de `+C` sur B** (`B → B+C`, `1:1`) | **`+0,25 pt`** (`0,9605 → 0,9630`) | `+0,01 pt` *(std `0,0164 → 0,0088`)* | **`+0,53 pt`** (`0,2854 → 0,2907`) | Synergie positive : `B+C (1:1)` atteint le meilleur compromis global (record interne + record `PlantDoc TEST` + variance divisée par 2 en externe). |
| **Effet du ratio `1:1` → `2:1`** (moy. 4 variantes) | `-0,34 pt` | **`-1,59 pts`** | `-2,63 pts` | **Dégradation systématique à `2:1`** : à `500` réelles + `1 000` synthétiques (`67 %` synthétique), le biais de distribution du GAN l'emporte sur l'apport de diversité. |

---

## 6. Analyse par classe et diagnostic du *domain shift* (PlantVillage → PlantDoc)

![F1 par classe interne et externe](phase3_figures/fig3_ablation_per_class.png)

![Matrices de confusion normalisées](phase3_figures/fig4_confusion_matrices.png)

### Enseignements majeurs par classe

1. **En interne (`PlantVillage Test`) — résolution du goulot `early_blight ↔ late_blight`** :
   - Les classes `healthy` (`0,99`), `septoria_leaf_spot` (`0,98`) et `tylcv` (`0,98–0,99`) sont déjà proches du plafond.
   - Le gain de **`modelB_plus_C_r1`** (`0,9630` vs `0,9552` `real_only` / `0,9605` `real_classic_aug`) provient directement de la paire la plus difficile :
     - **`early_blight`** : `0,9112` (`real_only`) / `0,9153` (`real_classic_aug`) → **`0,9299`** (`+1,87 pt` vs `real_only`, rappel `88 % → 91 %`).
     - **`late_blight`** : `0,9097` (`real_only`) / `0,9228` (`real_classic_aug`) → **`0,9311`** (`+2,14 pts` vs `real_only`).
2. **En externe (`PlantDoc Externe`) — forte chute de domaine et gain majeur sur `TYLCV`** :
   - **Effondrement de `healthy` en terrain (`F1 = 0,03–0,07`, rappel `2–3 %`)** : les matrices de confusion montrent que ~80–90 % des feuilles saines de terrain sont prédites comme `septoria` ou `early_blight`. Les fonds complexes (terre, ombres, tiges, autres feuilles) présents dans les recadrages C1 de PlantDoc sont interprétés comme des taches fongiques par un modèle entraîné uniquement sur le fond studio gris uniforme de PlantVillage.
   - **Saut spectaculaire sur `TYLCV` grâce aux images synthétiques** : le F1 externe sur `tylcv` passe de **`0,3755`** (`real_only`) et **`0,3570`** (`real_classic_aug`) à **`0,5725`** (`modelA_plus_C_r1`, **`+19,7 pts`**, rappel `26 % → 48 %`) et **`0,5162`** (`modelB_plus_C_r1`, **`+14,1 pts`**, rappel `26 % → 42 %`). Les variations chromatiques et morphologiques générées (chlorose/enroulement) généralisent nettement mieux au terrain que les seules augmentations photométriques classiques.

---

## 7. Limites, prudence statistique et gouvernance (`D09`)

1. **Intervalles de confiance bootstrap chevauchants** : bien que les gains moyens sur 3 graines soient reproductibles et à faible variance inter-graines (notamment `± 0,0069` à `± 0,0088` pour `A+C` et `B+C`), les **IC 95 % bootstrap par `group_id`** se chevauchent partiellement entre les meilleures configurations (`PV_test` : `[0,9465, 0,9778]` vs `[0,9413, 0,9773]` ; `PD_ext` : `[0,2306, 0,2957]` vs `[0,1839, 0,2514]`). Les gains sont donc **tendanciellement favorables et cohérents sur les 3 graines**, sans excès d'interprétation sur la significativité individuelle paire-à-paire.
2. **Plafond du *domain shift* studio → terrain** : générer des images synthétiques *depuis PlantVillage seul* ne peut pas inventer les arrière-plans complexes du terrain (raison pour laquelle le F1 macro externe plafonne autour de `0,26` contre `0,96` en interne). Une piste future évidente serait le détourage/remplacement de fond ou l'adaptation de domaine non supervisée.
3. **Résolution `64 × 64 px`** : imposée par le compromis matériel/budget (`D02`/`D07`), elle limite la visibilité des très fines lésions (notamment `septoria` vs `early_blight`).
4. **Points de gouvernance `D09` à rappeler lors de la soutenance / validation encadrante** :
   - Validation visuelle de la planche TYLCV PlantVillage (`reports/tylcv_expert_review.png`) et exclusions déclaratives PlantDoc (`tylcv-seminar-1-638.jpg`, `glyphosate.jpg`) actées par l'équipe en l'absence de retour dans les délais.
   - Effectif réduit du split `TEST` officiel de PlantDoc pour `tylcv` (`4` images / `29` crops), expliquant la largeur des IC 95 % sur `PlantDoc TEST` seul et justifiant le recours principal à l'ensemble externe `PlantDoc` (`458` groupes, bootstrap par `group_id`).
   - Périmètre PlantVillage `P1` (`leaf-map.json`) : `51,1 %` des images brutes TYLCV (échantillon non aléatoire, résultats non directement extrapolables au dataset complet non filtré).

---

## 8. Artéfacts et reproductibilité

- **Script de génération des figures et livrables** : [`scripts/generate_phase3_report.py`](../scripts/generate_phase3_report.py)
- **Récapitulatif numérique JSON** : [`reports/phase3_summary.json`](phase3_summary.json)
- **Livrables Modèle A** : [`deliverables/modelA/`](../deliverables/modelA/README.md) (`modelA_best760_G_ema.pkl`, lots ZIP `1:1` et `2:1`, planches & audit)
- **Livrables Modèle B & B+C** : [`deliverables/modelB/`](../deliverables/modelB/README.md) (`modelB_best840_G_ema.pkl`, lots ZIP `1:1` et `2:1` pour B et B+C, planches & audits)
