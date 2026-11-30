"""
Upper bound on undercounting from partial suppression of CDC mortality data.

Author: Gulnar Gasimzade

Purpose:
    CDC suppresses each overdose cause code (D1-D4) separately when it has
    fewer than 10 deaths. So even when a county-year total is reported, some
    categories may be hidden and the total can be an undercount.

    This script computes a worst-case bound: every hidden code is assumed to
    contain 9 deaths. It reports the bound for counties above 250k and 100k,
    and for Florida and Washington before and after each policy.

    Note: D3 (homicide) is hidden in almost every county before 2015, so the
    bound is conservative and the real undercount is likely much smaller.

Usage (from the repo root):
    py analysis/mortality_partial_suppression.py "<path-to-US_VitalStatistics-folder>"
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "merged_county_year.parquet"

if len(sys.argv) < 2:
    sys.exit(
        "Usage: py analysis/mortality_partial_suppression.py "
        '"<path-to-US_VitalStatistics-folder>"'
    )
SOURCE_DIR = Path(sys.argv[1])
if not SOURCE_DIR.is_dir():
    sys.exit(f"Error: folder not found: {SOURCE_DIR}")

OVERDOSE_CODES = ["D1", "D2", "D3", "D4"]
MAX_HIDDEN_PER_CODE = 9  # a suppressed code has at most 9 deaths
POLICY_YEARS = {"FL": 2010, "WA": 2012}
# Florida's 2010 is a transition year and is excluded from the main DiD,
# so it is also excluded from the pre/post comparison here.
TRANSITION_YEARS = {"FL": 2010}

# --- Raw CDC rows, one row per county-year-cause code ---
files = sorted(SOURCE_DIR.glob("Underlying Cause of Death, *.txt"))
raw = pd.concat([pd.read_csv(f, sep="\t", dtype=str) for f in files], ignore_index=True)
raw = raw[raw["Notes"].isna() & (raw["Deaths"] != "Missing")]
raw = raw.assign(
    county_fips=raw["County Code"].str.strip().str.zfill(5),
    year=pd.to_numeric(raw["Year"]).astype(int),
    deaths=pd.to_numeric(raw["Deaths"]),
)
od = raw[raw["Drug/Alcohol Induced Cause Code"].isin(OVERDOSE_CODES)]

# Per county-year: how many overdose codes are visible, and their total
visible = od.groupby(["county_fips", "year"]).agg(
    codes_visible=("deaths", "size"),
    reported_deaths=("deaths", "sum"),
).reset_index()

# --- Large counties (same rule as in mortality_suppression_analysis.py) ---
merged = pd.read_parquet(DATA_PATH)
mort = merged[merged["mortality_in_coverage"]]
county_pop = mort.groupby(["county_fips", "state_abbr"], as_index=False)["population"].mean()


def bound(df):
    """Reported deaths, worst-case hidden deaths, and maximum undercount share."""
    reported = df["reported_deaths"].sum()
    hidden = df["max_hidden"].sum()
    return pd.Series({
        "county_years": len(df),
        "reported_deaths": int(reported),
        "max_hidden_deaths": int(hidden),
        "max_undercount": round(hidden / (reported + hidden), 3),
    })


def summarize(threshold):
    large = county_pop[county_pop["population"] >= threshold]
    # Every large county x every year, so fully hidden county-years are included too
    grid = large[["county_fips", "state_abbr"]].merge(
        pd.DataFrame({"year": range(2003, 2016)}), how="cross"
    )
    grid = grid.merge(visible, on=["county_fips", "year"], how="left").fillna(
        {"codes_visible": 0, "reported_deaths": 0}
    )
    grid["max_hidden"] = (len(OVERDOSE_CODES) - grid["codes_visible"]) * MAX_HIDDEN_PER_CODE

    print(f"\n=== Counties with population >= {threshold:,} ===")
    print("All states:")
    print(bound(grid).to_string())

    for state, year in POLICY_YEARS.items():
        sub = grid[grid["state_abbr"] == state].copy()
        sub = sub[sub["year"] != TRANSITION_YEARS.get(state)]
        sub["period"] = sub["year"].map(lambda y: "pre" if y < year else "post")
        print(f"\n{state} (policy year {year}):")
        print(sub.groupby("period").apply(bound, include_groups=False).to_string())


if __name__ == "__main__":
    for threshold in [250_000, 100_000]:
        summarize(threshold)