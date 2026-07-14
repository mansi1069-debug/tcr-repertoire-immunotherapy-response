# TCR Repertoire Analysis of Anti-PD-1 Immunotherapy Response

Reanalysis of the melanoma nivolumab cohort from **Riaz et al., *Cell* 2017**
("Tumor and Microenvironment Evolution during Immunotherapy with Nivolumab"),
focused on immune repertoire sequencing and machine-learning-based response
prediction — the same problem space as immune-repertoire-driven precision
immunology platforms (e.g. SEQTR/IMPRINT at UNIL).

## What this project does

1. Parses **raw Adaptive Biotechnologies immunoSEQ TCR-beta repertoire
   files** (58 samples, 29 patients, paired pre-/on-treatment) — the
   same file format Immunarch's `repLoad()` and VDJtools recognize
   natively.
2. Computes standard immune repertoire metrics per sample: Shannon
   entropy, normalized entropy/clonality, Simpson diversity, Gini
   coefficient, D50, top-clone frequency, V/J gene usage entropy, and
   mean CDR3 length — the same metric families exposed by Immunarch's
   `repDiversity()` / `repClonality()` / `geneUsage()` and VDJtools'
   `CalcDiversityStats` / `CalcSegmentUsage`.
3. Merges repertoire features with clinical Best Overall Response (BOR)
   labels and builds two complementary classifiers (Random Forest,
   XGBoost) with SHAP interpretability:
   - **Baseline model**: pre-treatment repertoire → response
   - **Delta model**: pre-to-on-treatment repertoire *change* → response
4. Evaluates both with **Leave-One-Out Cross-Validation**, appropriate
   for a cohort this size (n=28), and reports results honestly.

## Why this dataset

Riaz et al. paired TCR-seq, WES, and RNA-seq with clinical outcomes in
melanoma patients on nivolumab — a public, well-characterized dataset
that mirrors the immune-repertoire-to-treatment-response problem this
kind of precision immunology work is built around, without requiring
access to proprietary clinical data.

## Getting the data

This repo does **not** include the raw data (58 TSV files, ~48 MB
compressed) — download it directly from the original authors:

```bash
git clone --depth 1 https://github.com/riazn/bms038_analysis.git
mkdir -p data/raw_repertoires
tar xzf bms038_analysis/data/tcr/Immunoseq.tgz -C /tmp/immunoseq_raw
cp /tmp/immunoseq_raw/Users/simsj/Desktop/TCR_DOWNSTREAM/bms_038/ForPortal/Immunoseq/*.tsv data/raw_repertoires/
cp bms038_analysis/data/bms038_clinical_data.csv data/
```

Source: Riaz N, Havel JJ, Makarov V, et al. *Tumor and Microenvironment
Evolution during Immunotherapy with Nivolumab.* Cell. 2017;171(4):934-949.
https://doi.org/10.1016/j.cell.2017.09.028

## Running the pipeline

```bash
pip install -r requirements.txt
bash run_all.sh
```

Or run each stage individually — see `src/01`-`04` in order.

## Results (honest reporting)

| Feature set | Model | LOOCV AUC | LOOCV accuracy |
|---|---|---|---|
| Baseline (pre-treatment) | Random Forest | 0.26 | 0.46 |
| Baseline (pre-treatment) | XGBoost | 0.44 | 0.54 |
| Delta (pre-to-on change) | Random Forest | 0.46 | 0.54 |
| Delta (pre-to-on change) | XGBoost | 0.45 | 0.50 |

**Neither feature set achieves strong discrimination at this sample
size.** This is reported deliberately rather than hidden: with n=28 and
12 engineered features, a small immunotherapy cohort is genuinely
under-powered for a repertoire-only classifier, and this null-ish
result is *consistent with the original paper's own conclusion* — Riaz
et al. found mutation load and neoantigen depletion to be stronger
individual predictors than repertoire clonality alone, with repertoire
dynamics adding a secondary, still-modest signal.

This mirrors the actual state of the field: single-modality immune
repertoire features are rarely sufficient on their own for treatment
response prediction, which is precisely why multi-modal approaches
(repertoire + expression + mutation + AI-driven integration) are the
active direction of the field.

## Limitations

- Small cohort (n=28 with usable pre/on pairs and evaluable BOR)
- Peripheral blood TCR-seq, not tumor-infiltrating — likely a weaker
  proxy for the local anti-tumor immune response than intratumoral
  repertoire
- No correction for multiple testing across 12 engineered features
- LOOCV, while appropriate for this sample size, still has higher
  variance than k-fold CV on larger cohorts

## Natural extensions (not implemented here)

- Combine repertoire features with the pre-treatment mutation burden
  data included in the same repository (`data/pre_therapy_nonsynonmous_mutations.csv`)
  to reproduce Riaz et al.'s finding that mutation load carries most of
  the individual predictive signal
- Add clonotype-level tracking (expanding/contracting clones between
  pre/on) rather than only repertoire-summary statistics
- Extend to the companion RNA-seq data (GEO GSE91061) for a combined
  repertoire + expression model

## Repo structure

```
├── data/
│   ├── raw_repertoires/          (not included -- see "Getting the data")
│   └── bms038_clinical_data.csv  (not included -- see "Getting the data")
├── src/
│   ├── 01_parse_repertoires.py
│   ├── 02_repertoire_features.py
│   ├── 03_merge_labels.py
│   └── 04_train_model.py
├── results/                      (generated)
├── figures/                      (generated)
├── requirements.txt
├── run_all.sh
└── README.md
```

## Tools/skills demonstrated

- Immune repertoire sequencing analysis: clonotype-level parsing,
  CDR3/V(D)J metrics, clonality, isotype/segment usage (Immunarch- and
  VDJtools-equivalent computations)
- Python (Pandas, NumPy, scikit-learn, XGBoost, SHAP)
- Small-cohort statistics: Leave-One-Out CV, honest null-result reporting
- Reproducible pipeline structure with clear staged scripts
