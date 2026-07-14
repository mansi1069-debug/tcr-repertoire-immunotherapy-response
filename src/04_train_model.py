"""
04_train_model.py

Trains classifiers to predict anti-PD-1 (nivolumab) response from TCR
repertoire features, comparing two framings:

  (A) BASELINE model  -- pre-treatment repertoire only.
      Clinically the most useful framing (predict before treatment starts),
      but expected to be a weaker signal on its own -- consistent with the
      broader immuno-oncology literature, where pre-treatment repertoire
      alone is rarely sufficient without paired mutational/expression data.

  (B) DELTA model      -- pre-to-on-treatment repertoire *change*.
      This mirrors what Riaz et al. (2017) themselves reported as more
      informative: how the repertoire moves after therapy starts.

With n=28 patients, a single held-out test split is too small to trust, so
both models are evaluated with Leave-One-Out Cross-Validation (LOOCV) --
standard, honest practice for small clinical cohorts. Results are reported
as-is, including if a model performs weakly; that is itself a legitimate
and informative finding for a biomarker feasibility study.

Output:
  results/model_performance.csv       (LOOCV AUC/accuracy, both models x both feature sets)
  results/shap_values_<best>.csv      (SHAP values for the best-performing model)
  figures/roc_curve_baseline.png
  figures/roc_curve_delta.png
  figures/shap_summary_<best>.png
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from sklearn.model_selection import LeaveOneOut
from xgboost import XGBClassifier

BASELINE_FEATURE_COLS = [
    "n_unique_clonotypes", "shannon_entropy", "shannon_entropy_norm", "clonality",
    "simpson_index", "gini_coefficient", "d50", "top_clone_freq",
    "top10_clone_freq_sum", "v_gene_usage_entropy", "j_gene_usage_entropy",
    "mean_cdr3_length",
]
DELTA_FEATURE_COLS = [f"{c}_delta" for c in BASELINE_FEATURE_COLS]


def get_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=2, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            random_state=42,
        ),
    }


def run_loocv(X, y, models):
    loo = LeaveOneOut()
    oof = {name: np.zeros(len(y)) for name in models}
    for name, model in models.items():
        for train_idx, test_idx in loo.split(X):
            model.fit(X[train_idx], y[train_idx])
            oof[name][test_idx] = model.predict_proba(X[test_idx])[:, 1]
    return oof


def evaluate(oof, y, label, perf_rows):
    for name, probs in oof.items():
        auc = roc_auc_score(y, probs)
        acc = accuracy_score(y, (probs >= 0.5).astype(int))
        print(f"  [{label}] {name}: LOOCV AUC = {auc:.3f}, LOOCV accuracy = {acc:.3f}")
        perf_rows.append({"feature_set": label, "model": name, "LOOCV_AUC": auc, "LOOCV_accuracy": acc})


def plot_roc(oof, y, label, path):
    plt.figure(figsize=(5, 5))
    for name, probs in oof.items():
        fpr, tpr, _ = roc_curve(y, probs)
        auc = roc_auc_score(y, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Response prediction — {label} repertoire (LOOCV)", fontsize=11)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}")


perf_rows = []

# --- (A) Baseline model -----------------------------------------------------
print("Baseline (pre-treatment) model:")
df_base = pd.read_csv("results/modeling_table.csv")
X_base = df_base[BASELINE_FEATURE_COLS].to_numpy()
y_base = df_base["responder"].to_numpy()

models_base = get_models()
oof_base = run_loocv(X_base, y_base, models_base)
evaluate(oof_base, y_base, "baseline", perf_rows)
plot_roc(oof_base, y_base, "baseline (pre-treatment)", "figures/roc_curve_baseline.png")

# --- (B) Delta (pre-to-on change) model -------------------------------------
print("\nDelta (pre-to-on treatment change) model:")
df_delta = pd.read_csv("results/modeling_table_delta.csv")
X_delta = df_delta[DELTA_FEATURE_COLS].to_numpy()
y_delta = df_delta["responder"].to_numpy()

models_delta = get_models()
oof_delta = run_loocv(X_delta, y_delta, models_delta)
evaluate(oof_delta, y_delta, "delta", perf_rows)
plot_roc(oof_delta, y_delta, "pre-to-on change", "figures/roc_curve_delta.png")

# Save performance summary
perf = pd.DataFrame(perf_rows)
perf.to_csv("results/model_performance.csv", index=False)
print("\nSaved results/model_performance.csv")
print(perf.to_string(index=False))

# --- SHAP on the best-performing model/feature-set combo -------------------
best_row = perf.sort_values("LOOCV_AUC", ascending=False).iloc[0]
print(f"\nBest combo: {best_row['feature_set']} / {best_row['model']} "
      f"(LOOCV AUC={best_row['LOOCV_AUC']:.3f})")

if best_row["feature_set"] == "delta":
    X_best, y_best, cols_best = X_delta, y_delta, DELTA_FEATURE_COLS
else:
    X_best, y_best, cols_best = X_base, y_base, BASELINE_FEATURE_COLS

best_model = get_models()[best_row["model"]]
best_model.fit(X_best, y_best)

explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_best)
if isinstance(shap_values, list):
    shap_values = shap_values[1]
elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    # newer shap versions return (n_samples, n_features, n_classes) for RF
    shap_values = shap_values[:, :, 1]

shap_df = pd.DataFrame(shap_values, columns=cols_best)
shap_df.to_csv(f"results/shap_values_{best_row['feature_set']}.csv", index=False)

plt.figure()
shap.summary_plot(shap_values, X_best, feature_names=cols_best, show=False)
plt.tight_layout()
out_fig = f"figures/shap_summary_{best_row['feature_set']}.png"
plt.savefig(out_fig, dpi=150, bbox_inches="tight")
print(f"Saved {out_fig}")
