"""
Exploratory analysis of suppressed CDC mortality values.

Author: Gulnar Gasimzade

Purpose:
    CDC suppresses county-year overdose death counts below 10. This script
    explores where suppression happens and was used to choose the mortality
    sample for the policy analysis: counties with an average 2003-2015
    population of at least 250,000.

    1. Reporting by county population size (all US counties):
       shows why a population threshold is needed and why 250k was chosen.
    2. Counties above 250k and 100k, by state:
       shows which states can be used as mortality control states.
    3. Reporting before and after each policy in Florida and Washington.

    analysis/mortality_sample_validation.py then validates the final
    Florida and Washington samples at both thresholds.

Usage (from the repo root):
    py analysis/mortality_suppression_analysis.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "merged_county_year.parquet"

POLICY_YEARS = {"FL": 2010, "WA": 2012}
# Florida's 2010 is a transition year and is excluded from the main DiD,
# so it is also excluded from the pre/post comparison here.
TRANSITION_YEARS = {"FL": 2010}

merged = pd.read_parquet(DATA_PATH)

# Only county-years where CDC mortality data exists (2003-2015).
# Outside this range, missing deaths mean "no data", not "suppressed".
mort = merged[merged["mortality_in_coverage"]].copy()
print("County-years in mortality coverage:", len(mort))
print("Share with reported overdose deaths:", round(mort["overdose_reported"].mean(), 3))


# ---------------------------------------------------------------------
# 1. Is suppression concentrated in small counties?
# ---------------------------------------------------------------------
bins = [0, 25_000, 50_000, 100_000, 250_000, 500_000, float("inf")]
labels = ["<25k", "25k-50k", "50k-100k", "100k-250k", "250k-500k", "500k+"]
mort["pop_group"] = pd.cut(mort["population"], bins=bins, labels=labels)

summary = mort.groupby("pop_group", observed=True).agg(
    county_years=("county_fips", "size"),
    share_reported=("overdose_reported", "mean"),
    population=("population", "sum"),
)
summary["share_of_population"] = summary["population"] / summary["population"].sum()
summary = summary.drop(columns="population")

print("\n1. Reporting by county population size:")
print(summary.round(3).to_string())


# ---------------------------------------------------------------------
# 2. How many counties pass each threshold, by state?
# ---------------------------------------------------------------------
# One fixed population number per county (average over 2003-2015),
# so a county does not move in and out of the sample over time.
county_pop = mort.groupby(["county_fips", "state_abbr"], as_index=False)["population"].mean()

for threshold in [250_000, 100_000]:
    county_pop[f"above_{threshold // 1000}k"] = county_pop["population"] >= threshold

state_summary = county_pop.groupby("state_abbr").agg(
    counties=("county_fips", "size"),
    above_250k=("above_250k", "sum"),
    above_100k=("above_100k", "sum"),
)

# Share of each state's population living in the selected counties
total = county_pop.groupby("state_abbr")["population"].sum()
for col in ["above_250k", "above_100k"]:
    covered = county_pop[county_pop[col]].groupby("state_abbr")["population"].sum()
    state_summary[f"pop_share_{col[6:]}"] = (covered / total).fillna(0).round(2)

print("\n2. Counties above each threshold, by state:")
print(state_summary.to_string())


# ---------------------------------------------------------------------
# 3. Reporting before and after each policy (counties >= 250k)
# ---------------------------------------------------------------------
large = county_pop.loc[county_pop["above_250k"], "county_fips"]

for state, year in POLICY_YEARS.items():
    sub = mort[(mort["state_abbr"] == state) & (mort["county_fips"].isin(large))].copy()
    sub = sub[sub["year"] != TRANSITION_YEARS.get(state)]
    sub["period"] = sub["year"].map(lambda y: "pre" if y < year else "post")
    print(f"\n3. {state} (policy year {year}), counties >= 250k:")
    print("  Counties:", sorted(sub["county_name"].unique()))
    print(sub.groupby("period")["overdose_reported"].agg(["size", "mean"])
          .rename(columns={"size": "county_years", "mean": "share_reported"})
          .round(3).to_string())