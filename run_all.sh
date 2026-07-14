#!/usr/bin/env bash
# Runs the full pipeline end to end, in order.
# Assumes raw Immunoseq TCR files are already in data/raw_repertoires/
# and the clinical metadata CSV is in data/bms038_clinical_data.csv
# (see README.md "Getting the data" for download instructions).

set -euo pipefail

echo "== Step 1: Parse raw repertoires =="
python3 src/01_parse_repertoires.py

echo
echo "== Step 2: Compute repertoire diversity/clonality features =="
python3 src/02_repertoire_features.py

echo
echo "== Step 3: Merge with clinical response labels =="
python3 src/03_merge_labels.py

echo
echo "== Step 4: Train models (baseline + delta), SHAP =="
python3 src/04_train_model.py

echo
echo "Done. See results/ for tables and figures/ for plots."
