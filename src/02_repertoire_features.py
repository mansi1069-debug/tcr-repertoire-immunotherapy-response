"""
02_repertoire_features.py

Computes standard immune repertoire metrics per sample from the cleaned
clonotype tables produced by 01_parse_repertoires.py. These are the same
metrics families exposed by Immunarch's repDiversity()/repClonality()/
geneUsage() functions and by VDJtools' CalcDiversityStats / CalcSegmentUsage
routines:

  - Shannon entropy & normalized entropy (evenness)
  - Clonality (1 - normalized entropy)          [as used in Riaz et al. 2017]
  - Simpson diversity index
  - Gini coefficient (repertoire inequality)
  - D50 (number of top clonotypes making up 50% of the repertoire, normalized)
  - Top-clone frequency (largest single clonotype's share of the repertoire)
  - Unique productive clonotype count
  - V-gene and J-gene usage entropy (diversity of V/J segment usage)

Output: results/repertoire_features.csv  (one row per sample)
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLONO_DIR = Path("results/clonotypes_clean")
OUT_PATH = Path("results/repertoire_features.csv")


def shannon_entropy(freqs: np.ndarray) -> float:
    freqs = freqs[freqs > 0]
    return float(-(freqs * np.log2(freqs)).sum())


def gini_coefficient(counts: np.ndarray) -> float:
    x = np.sort(counts.astype(float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum.sum() / cum[-1])) / n)


def d50(freqs_sorted_desc: np.ndarray) -> float:
    cum = np.cumsum(freqs_sorted_desc)
    n_clones_for_50 = int(np.searchsorted(cum, 0.5) + 1)
    return n_clones_for_50 / len(freqs_sorted_desc)


def gene_usage_entropy(gene_series: pd.Series, weights: pd.Series) -> float:
    usage = weights.groupby(gene_series).sum()
    usage = usage / usage.sum()
    return shannon_entropy(usage.values)


def compute_features(df: pd.DataFrame) -> dict:
    freqs = df["freq"].to_numpy()
    freqs_sorted = np.sort(freqs)[::-1]
    counts = df["count"].to_numpy()

    H = shannon_entropy(freqs)
    H_max = np.log2(len(freqs)) if len(freqs) > 1 else np.nan
    H_norm = H / H_max if H_max else np.nan  # evenness
    clonality = 1 - H_norm if H_norm == H_norm else np.nan  # NaN-safe

    simpson = float((freqs**2).sum())  # Simpson's index (higher = less diverse)

    return {
        "n_unique_clonotypes": len(df),
        "shannon_entropy": H,
        "shannon_entropy_norm": H_norm,
        "clonality": clonality,
        "simpson_index": simpson,
        "gini_coefficient": gini_coefficient(counts),
        "d50": d50(freqs_sorted),
        "top_clone_freq": float(freqs_sorted[0]) if len(freqs_sorted) else np.nan,
        "top10_clone_freq_sum": float(freqs_sorted[:10].sum()),
        "v_gene_usage_entropy": gene_usage_entropy(df["v_gene"], df["freq"]),
        "j_gene_usage_entropy": gene_usage_entropy(df["j_gene"], df["freq"]),
        "mean_cdr3_length": float(np.average(df["cdr3_length"], weights=df["freq"])),
    }


def main():
    manifest = pd.read_csv("results/sample_manifest.csv")
    rows = []
    for _, row in manifest.iterrows():
        sample_id = row["sample_id"]
        clono = pd.read_parquet(CLONO_DIR / f"{sample_id}.parquet")
        feats = compute_features(clono)
        feats["sample_id"] = sample_id
        feats["patient"] = row["patient"]
        feats["timepoint"] = row["timepoint"]
        rows.append(feats)
        print(f"  {sample_id}: clonality={feats['clonality']:.3f}  "
              f"unique_clones={feats['n_unique_clonotypes']}")

    features = pd.DataFrame(rows)
    cols = ["sample_id", "patient", "timepoint"] + [
        c for c in features.columns if c not in ("sample_id", "patient", "timepoint")
    ]
    features = features[cols]
    features.to_csv(OUT_PATH, index=False)
    print(f"\nWrote repertoire features for {len(features)} samples -> {OUT_PATH}")


if __name__ == "__main__":
    main()
