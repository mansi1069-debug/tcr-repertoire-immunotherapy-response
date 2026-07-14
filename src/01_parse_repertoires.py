"""
01_parse_repertoires.py

Parses raw Adaptive Biotechnologies immunoSEQ TCR-beta repertoire files
(the same 47-column export format that Immunarch's repLoad() and MiXCR-adjacent
tools like VDJtools recognize as the "immunoseq"/"adaptive" format) into a
clean, standardized per-clonotype table.

Input : data/raw_repertoires/*.tsv   (one file per patient per timepoint)
Output: results/clonotypes_clean/*.parquet  (filtered, standardized clonotypes)
        results/sample_manifest.csv          (patient/timepoint index)

Filtering mirrors the "productive-only" filter used by MiXCR/Immunarch by
default: keep only clonotypes with sequenceStatus == "In" (productive,
in-frame, no stop codon), matching Immunarch's `.productive` filter and
VDJtools' `Convert` productive-only mode.
"""

import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw_repertoires")
OUT_DIR = Path("results/clonotypes_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEEP_COLS = {
    "aminoAcid": "cdr3aa",
    "nucleotide": "cdr3nt",
    "count (templates)": "count",
    "frequencyCount (%)": "freq_pct",
    "cdr3Length": "cdr3_length",
    "vGeneName": "v_gene",
    "jGeneName": "j_gene",
    "sequenceStatus": "seq_status",
}


def parse_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", low_memory=False)
    df = df[list(KEEP_COLS.keys())].rename(columns=KEEP_COLS)

    # Productive-only filter (equivalent to Immunarch's default .productive filter)
    df = df[df["seq_status"] == "In"].copy()
    df = df[df["cdr3aa"].notna() & (df["cdr3aa"] != "")]

    # Recompute frequency from counts after filtering, so frequencies sum to 1
    # within the productive repertoire (standard practice before diversity calcs)
    total = df["count"].sum()
    df["freq"] = df["count"] / total
    return df.drop(columns=["seq_status", "freq_pct"])


def main():
    manifest_rows = []
    files = sorted(RAW_DIR.glob("*.tsv"))
    print(f"Found {len(files)} raw repertoire files")

    for f in files:
        m = re.match(r"(Pt\d+)_(pre|on)\.tsv", f.name)
        if not m:
            print(f"  SKIP (unrecognized filename): {f.name}")
            continue
        patient, timepoint = m.groups()

        clonotypes = parse_one(f)
        out_path = OUT_DIR / f"{patient}_{timepoint}.parquet"
        clonotypes.to_parquet(out_path, index=False)

        manifest_rows.append(
            {
                "patient": patient,
                "timepoint": timepoint,
                "sample_id": f"{patient}_{timepoint}",
                "n_clonotypes_productive": len(clonotypes),
                "total_templates": int(clonotypes["count"].sum()),
            }
        )
        print(f"  {f.name}: {len(clonotypes)} productive clonotypes")

    manifest = pd.DataFrame(manifest_rows).sort_values(["patient", "timepoint"])
    manifest.to_csv("results/sample_manifest.csv", index=False)
    print(f"\nWrote manifest for {len(manifest)} samples -> results/sample_manifest.csv")


if __name__ == "__main__":
    main()
