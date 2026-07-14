"""
03_merge_labels.py

Merges engineered repertoire features (pre-treatment baseline) with clinical
response labels (Best Overall Response, BOR) from the published cohort
metadata, producing the modeling table used for response prediction.

Response is binarized the way most immunotherapy repertoire studies define
clinical benefit:
    Responder     = CR, PR, or SD  (BOR in {CR, PR, SD})
    Non-responder = PD

We model PRE-treatment (baseline) repertoire -> response, since predicting
response *before* treatment starts (from baseline repertoire alone) is the
clinically useful, IMPRINT-relevant framing -- by the time "on-treatment"
samples exist, the clinical decision has already been made.

Output: results/modeling_table.csv
"""

import pandas as pd

features = pd.read_csv("results/repertoire_features.csv")
clinical = pd.read_csv("data/bms038_clinical_data.csv")

# Keep baseline (pre-treatment) repertoire samples only
pre = features[features["timepoint"] == "pre"].copy()

# Clinical table is indexed by Sample (e.g. "Pt1_pre"); align on that
clinical_pre = clinical[clinical["SampleType"] == "pre"].copy()
clinical_pre = clinical_pre.rename(columns={"Sample": "sample_id"})

merged = pre.merge(
    clinical_pre[["sample_id", "PatientID", "Cohort", "SubtypeEZ", "BOR", "myBOR", "PFS", "OS"]],
    on="sample_id",
    how="inner",
)

merged = merged[merged["BOR"] != "NE"].copy()
merged["responder"] = merged["BOR"].apply(lambda x: 0 if x == "PD" else 1)

print(f"Merged {len(merged)} patients with both repertoire features and clinical BOR")
print(merged["BOR"].value_counts())
print(merged["responder"].value_counts().rename({0: "non-responder (PD)", 1: "responder (CR/PR/SD)"}))

merged.to_csv("results/modeling_table.csv", index=False)
print("\nWrote results/modeling_table.csv (baseline / pre-treatment features)")

# ---------------------------------------------------------------------------
# Secondary analysis: pre-to-on-treatment REPERTOIRE CHANGE ("delta") features.
# The original Riaz et al. 2017 paper found that repertoire dynamics after
# treatment starts were more informative of response than baseline alone --
# a common pattern in immunotherapy biomarker studies. We build this as a
# second, complementary model rather than discarding the (expected) weak
# baseline-only signal.
# ---------------------------------------------------------------------------
FEATURE_COLS = [c for c in features.columns if c not in ("sample_id", "patient", "timepoint")]

pre_idx = features[features["timepoint"] == "pre"].set_index("patient")
on_idx = features[features["timepoint"] == "on"].set_index("patient")
common_patients = pre_idx.index.intersection(on_idx.index)

delta = on_idx.loc[common_patients, FEATURE_COLS] - pre_idx.loc[common_patients, FEATURE_COLS]
delta.columns = [f"{c}_delta" for c in delta.columns]
delta["PatientID"] = common_patients

clinical_idx = clinical_pre.set_index("PatientID")
delta = delta.join(clinical_idx[["BOR", "Cohort", "SubtypeEZ", "PFS", "OS"]], on="PatientID")
delta = delta[delta["BOR"] != "NE"].copy()
delta["responder"] = delta["BOR"].apply(lambda x: 0 if x == "PD" else 1)

delta.to_csv("results/modeling_table_delta.csv", index=False)
print(f"Wrote results/modeling_table_delta.csv ({len(delta)} patients, pre-to-on change features)")
