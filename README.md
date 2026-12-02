# The Split Decides the Score

**Partition Instability in Cross-Region Crop Yield Benchmarks**

Accepted at **NeurIPS TCCML 2026 (Tackling Climate Change with Machine Learning)**

Shourya Viren Mehta | Cornell University | svm38@cornell.edu

[Paper on OpenReview](https://openreview.net/forum?id=BpQscPjdG9) | [NeurIPS poster page](https://neurips.cc/virtual/2026/174675) | [Citation](#citation)

---

Leave-one-region-out evaluation is a common test of whether a crop yield
model generalizes to places it has never seen. This paper shows that the
result depends on an under-examined design choice: how the map is divided
into regions. On the same 8,691 U.S. corn county-years and under an
identical leakage-controlled protocol, changing only the region definition
changes which method ranks first and how difficult the benchmark appears.

## Key results

- **A different winner under each map.** On monthly features, local-only
  ridge ranks first under the state-level map (macro R² +0.009), the
  meta-learned CCPA under the official county map (+0.165), and a fine-tuned
  MLP under climate clusters (+0.192). Method rankings agree across maps at
  Spearman ρ as low as 0.64.
- **44.5% of county-years misassigned by the state-level shortcut.** The
  official Farm Resource Regions are drawn county by county and cross state
  lines, so assigning whole states misplaces nearly half the data and leaves
  out 3 of the 9 regions. In that map's most influential fold, Basin and
  Range, 30 of 31 counties actually belong to the Fruitful Rim. Largely
  because of this fold, zero-shot ridge scores −5.48 macro R² under the
  state-level map and −0.81 under the official county map.
- **Transfer follows local predictability (r = +0.74).** Across 22 held-out
  folds (not independent), the fine-tuned MLP's transfer R² tracks how well
  each region can be predicted from its own data (within-region
  cross-validated R²). Part of this link is mechanical, since both measures
  share the region's yield variance. The climate-distance signal is fragile:
  its correlation with transfer efficiency (transfer R² divided by
  within-region R²) is −0.76 across all folds and −0.29 once the single
  mislabeled Basin and Range fold is removed.
- **The most self-predictable region is the hardest zero-shot target.** The
  Fruitful Rim (Pacific coast, Florida, parts of the Southwest) has the
  highest within-region R² in the study (0.79), yet zero-shot ridge scores
  −2.96 there, the worst fold under the official map. Ridge fit on just 32
  local labels reaches +0.74. The region's ridge coefficients are orthogonal
  to the training pool's (cosine −0.01), consistent with irrigation
  decoupling yield from rainfall.
- **CCPA beats fine-tuning in 8 of 8 regions under one map and 1 of 8 under
  another.** On monthly features, CCPA leads the fine-tuned MLP in all 5
  seeds and all 8 regions under the official county map (+0.115 macro R²)
  but wins only 1 of 8 regions under climate clusters. It roughly ties under
  the state-level map (−0.011) and trails under all three maps on seasonal
  features.
- **1,540 held-out evaluations, reproducible without a GPU.** 210 runs (7
  methods × 3 maps × 2 feature sets × 5 seeds), with leakage assertions on
  every split and byte-identical reruns. The full sweep retrains in about 40
  minutes on an 18-core CPU, and the tables below rebuild from committed
  results in about a second.

## Context

The closest precedent is the modifiable areal unit problem in geography:
statistics computed over areas change with how the areas are drawn.
Openshaw and Taylor (1979) regrouped Iowa's 99 counties into alternative
zoning systems and found that the correlation between Republican vote
share and the share of residents over 65 shifted with the zoning. NLP has
documented a related problem with benchmark splits (Gorman and Bedrick,
2019; Søgaard et al., 2021). This work measures the effect in
out-of-distribution crop yield benchmarks, where the region map decides
which places a model must generalize to.

## Setup

- **Task.** Predict county corn yield (bushels per acre) in a region held
  out of training.
- **Data.** 8,691 county-years from 2017 to 2022: USDA county yields joined
  to WRF-HRRR weather from CropNet (Lin et al., 2024). Two feature sets:
  5 season-long climate variables (temperature, precipitation, humidity,
  radiation, and vapor pressure deficit), or 35 monthly features (the same
  5 variables for each month from April to October).
- **Region maps.**
  - *State-level map:* whole states assigned to USDA ERS Farm Resource
    Regions (6 folds).
  - *Official county map:* Farm Resource Regions assigned county by county
    with the ERS crosswalk (8 folds; Basin and Range has only 9 corn
    county-years and is excluded).
  - *Climate clusters:* k-means (k = 8) on standardized county means of the
    35 monthly features (8 folds).
- **Methods.** Two zero-shot baselines trained only on the other regions:
  `ridge` and `mlp`. Five methods that also receive 32 labeled county-years
  from the held-out region: `ridge_support_only` (ridge on the local labels
  alone), `ridge_refit` (ridge refit on the pool plus the local labels),
  `mlp_finetune` (pooled MLP fine-tuned on the local labels), `ccpa` (CCPA,
  the Climate-Conditioned Phenological Adapter: a MAML-trained network with
  FiLM climate conditioning), and `ccpa_no_climate` (CCPA without FiLM).
- **Metric.** Macro R², weighting each held-out region equally. The 32
  local labels are excluded from scoring.

## Results

Macro R², mean ± s.d. over 5 seeds. Bold marks the best method under each
map.

### Monthly features (35)

| Method | Local labels | State-level map (6 folds) | Official county map (8 folds) | Climate clusters (8 folds) |
|---|---|---|---|---|
| `ridge` | 0 | −5.484 ± 1.078 | −0.810 ± .012 | −0.429 ± .017 |
| `mlp` | 0 | −2.717 ± 1.275 | −0.324 ± .074 | +0.021 ± .063 |
| `ridge_support_only` | 32 | **+0.009 ± .182** | +0.113 ± .043 | −0.113 ± .348 |
| `ridge_refit` | 32 | −3.005 ± .653 | −0.657 ± .028 | −0.311 ± .021 |
| `mlp_finetune` | 32 | −0.139 ± .140 | +0.050 ± .028 | **+0.192 ± .029** |
| `ccpa_no_climate` | 32 | −0.303 ± .075 | +0.008 ± .059 | +0.102 ± .017 |
| `ccpa` | 32 | −0.149 ± .079 | **+0.165 ± .030** | +0.171 ± .028 |

### Seasonal features (5)

| Method | Local labels | State-level map (6 folds) | Official county map (8 folds) | Climate clusters (8 folds) |
|---|---|---|---|---|
| `ridge` | 0 | −1.722 ± .270 | −0.773 ± .006 | −0.553 ± .012 |
| `mlp` | 0 | −1.913 ± .496 | −0.725 ± .090 | −0.223 ± .055 |
| `ridge_support_only` | 32 | **+0.043 ± .020** | **+0.089 ± .024** | −0.036 ± .035 |
| `ridge_refit` | 32 | −1.408 ± .223 | −0.740 ± .006 | −0.502 ± .015 |
| `mlp_finetune` | 32 | −0.273 ± .115 | −0.104 ± .029 | **−0.019 ± .022** |
| `ccpa_no_climate` | 32 | −0.560 ± .172 | −0.477 ± .020 | −0.251 ± .021 |
| `ccpa` | 32 | −0.413 ± .058 | −0.303 ± .042 | −0.111 ± .024 |

FiLM climate conditioning beats the no-climate ablation in all 6 map and
feature-set combinations (+0.07 to +0.17 macro R²). The ablation also has
about half the parameters (12,737 vs. 25,633 on monthly features), so
conditioning and capacity are not separated. Given the same 32 labels and
fine-tuning steps, CCPA trails the fine-tuned MLP, which has 5.8× fewer
parameters on monthly features, in 5 of 6 combinations.

## Reproducing the results

Rebuild both tables from the committed per-seed results, with no training:

```bash
git clone https://github.com/shourya0mehta/cross-region-crop-yield-benchmark
cd cross-region-crop-yield-benchmark
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python training/make_main_table.py
```

The script reads `results/partitions/` and finishes in about a second.
`requirements.txt` covers the analysis code and works on Python 3.9+.

Retraining needs `requirements-train.txt` in a Python 3.9 environment
(learn2learn 0.2.0 does not build on Python 3.11 or later) and the master
datasets, which `data/build_master*.py` and `data/build_partitions.py`
build from the USDA and HRRR source files. The ERS county crosswalk is
included as `data/reglink.xls`. The full sweep is CPU-only and takes about
40 minutes on an 18-core machine with the four `loco_eval.py` runs in
parallel, or a few hours run serially. Runs are seeded and byte-identical
on rerun. Exact commands are at the end of
[`results/FINDINGS.md`](results/FINDINGS.md).

## Repository layout

    data/       dataset and region-map builders (USDA, WRF-HRRR, ERS crosswalk)
    models/     MLP baseline and the CCPA architecture
    training/   leave-one-region-out evaluation, support-size sweep, shift analysis, tables, figures
    results/    per-seed results, figures, and FINDINGS.md (extended analysis and run commands)

## Limitations

- Results cover U.S. corn from 2017 to 2022 with tabular climate features
  only, without satellite or foundation-model inputs.
- The task is retrospective. Local labels are sampled county-years and the
  weather covers the full season, so no claim is made about in-season
  forecasting.
- The 22 held-out folds come from three overlapping maps of the same data,
  so the association results are correlational and the folds are not
  independent.
- Within-region R² and transfer R² share each region's yield variance,
  which makes part of their correlation mechanical. The efficiency ratio
  above is the paper's check on this.
- Matching the 32 local labels does not equalize architecture or
  pre-training (MAML trains on region-balanced episodes, the MLP on pooled
  rows), so the CCPA comparison is between systems.

## References

- Heimlich, R. *Farm Resource Regions.* USDA ERS Agricultural Information
  Bulletin 760, 2000. County crosswalk included as `data/reglink.xls`.
- Lin, F., et al. *CropNet: An Open Large-Scale Dataset with Multiple
  Modalities for Climate Change-aware Crop Yield Predictions.* KDD, 2024.
- Chakravarty, A. *A Systematic Evaluation of Out-of-Distribution
  Generalization in Crop Yield Prediction.* TMLR, 2026. Earlier version:
  arXiv:2510.07350.
- Adjei, Y. O. *Do Foundation Model Embeddings Improve Cross-Country Crop
  Yield Generalisation? A Leave-One-Country-Out Evaluation in Sub-Saharan
  Africa.* arXiv:2605.08113, 2026.
- Openshaw, S., and Taylor, P. J. A million or so correlation coefficients:
  three experiments on the modifiable areal unit problem. In N. Wrigley
  (ed.), *Statistical Applications in the Spatial Sciences*, 1979.
- Gorman, K., and Bedrick, S. We need to talk about standard splits. ACL,
  2019.
- Søgaard, A., Ebert, S., Bastings, J., and Filippova, K. We need to talk
  about random splits. EACL, 2021.
- Finn, C., Abbeel, P., and Levine, S. Model-agnostic meta-learning for
  fast adaptation of deep networks. ICML, 2017.
- Perez, E., Strub, F., de Vries, H., Dumoulin, V., and Courville, A. FiLM:
  Visual reasoning with a general conditioning layer. AAAI, 2018.

## Citation

```bibtex
@inproceedings{mehta2026split,
  title     = {The Split Decides the Score: Partition Instability in Cross-Region Crop Yield Benchmarks},
  author    = {Mehta, Shourya Viren},
  booktitle = {NeurIPS TCCML 2026 (Tackling Climate Change with Machine Learning)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=BpQscPjdG9}
}
```
