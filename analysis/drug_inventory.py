"""Break down opioid shipments (MME) by drug.

Answers "which drugs are in the analysis?" by streaming the raw ARCOS
file with the same filters used to build the shipments panel
(shipments-dataset.py), and summing MME by state, drug and year.

Outputs:
  results/tables/mme_by_drug_state_year.csv  (full breakdown)
  results/tables/drug_mme_shares.csv         (share of MME by drug, 2006-2015,
                                              for each analysis group)

The full scan of arcos_all.zip takes a while. Once the first CSV exists,
re-running the script only rebuilds the summary table (pass --rescan to
force a new scan).
"""

import importlib.util
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "arcos_all.zip"
TABLE_DIR = ROOT / "results" / "tables"
BREAKDOWN_PATH = TABLE_DIR / "mme_by_drug_state_year.csv"
SHARES_PATH = TABLE_DIR / "drug_mme_shares.csv"

ANALYSIS_START, ANALYSIS_END = 2006, 2015

# States used in the shipment comparisons (see policy_analysis.py).
GROUPS = {
    "Florida": ["FL"],
    "FL controls (PA, DE, ME)": ["PA", "DE", "ME"],
    "Washington": ["WA"],
    "WA controls (AZ, UT, CA)": ["AZ", "UT", "CA"],
}


def load_shipment_filters():
    """Import filter_chunk from shipments-dataset.py so filters stay identical."""
    spec = importlib.util.spec_from_file_location(
        "shipments_dataset", ROOT / "shipments-dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan_arcos():
    """Stream ARCOS and sum MME by state, drug and year."""
    shipments = load_shipment_filters()
    cols = shipments.COLS + ["DRUG_NAME"]

    parts = []
    with zipfile.ZipFile(ZIP_PATH) as zf, zf.open("arcos_all.tsv") as f:
        reader = pd.read_csv(
            f,
            sep="\t",
            usecols=cols,
            dtype={"MME": "float64"},
            chunksize=shipments.CHUNKSIZE,
            low_memory=False,
        )
        for i, chunk in enumerate(reader):
            kept = shipments.filter_chunk(chunk)
            year = kept["TRANSACTION_DATE"].str[:4].astype(int).rename("year")
            parts.append(kept.groupby(["BUYER_STATE", "DRUG_NAME", year])["MME"].sum())
            print(f"chunk {i}: {len(chunk):,} read, {len(kept):,} kept", flush=True)

    breakdown = (
        pd.concat(parts)
        .groupby(level=[0, 1, 2])
        .sum()
        .reset_index()
        .rename(columns={"BUYER_STATE": "state_abbr", "DRUG_NAME": "drug", "MME": "mme"})
    )
    assert breakdown["year"].between(2006, 2019).all()
    return breakdown


def summarize_shares(breakdown):
    """Share of total MME by drug for each analysis group and nationally."""
    window = breakdown[breakdown["year"].between(ANALYSIS_START, ANALYSIS_END)]

    groups = dict(GROUPS)
    groups["United States"] = sorted(window["state_abbr"].unique())

    columns = {}
    for name, states in groups.items():
        mme = window[window["state_abbr"].isin(states)].groupby("drug")["mme"].sum()
        columns[name] = mme / mme.sum()

    shares = pd.DataFrame(columns).fillna(0)
    return shares.sort_values("United States", ascending=False)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    if BREAKDOWN_PATH.exists() and "--rescan" not in sys.argv:
        breakdown = pd.read_csv(BREAKDOWN_PATH)
    else:
        breakdown = scan_arcos()
        breakdown.to_csv(BREAKDOWN_PATH, index=False)

    shares = summarize_shares(breakdown)
    shares.round(4).to_csv(SHARES_PATH, index_label="drug")

    print(f"\n=== Share of MME by drug, {ANALYSIS_START}-{ANALYSIS_END} ===")
    print(shares.to_string(float_format="{:.1%}".format))


if __name__ == "__main__":
    main()
