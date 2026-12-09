"""Document missing mortality data and justify the county-size cutoff.

CDC WONDER suppresses county death counts below 10, so many small
counties have no reported overdose deaths in a given year. This script
shows, for every state in the mortality comparisons (treated and
control), how much data each county-size cutoff keeps and whether
reporting changes between the pre- and post-policy periods.

If reporting rises after the policy (for example because growing death
counts push more counties above the suppression threshold), changes in
which counties we observe could be mistaken for a policy effect. The
main sample (counties averaging >= 250,000 residents in 2003-2015) is
chosen so that reporting is near-complete and stable in both periods.

Output: results/tables/mortality_missingness.csv
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "merged_county_year.parquet"
TABLE_DIR = ROOT / "results" / "tables"
OUTPUT_PATH = TABLE_DIR / "mortality_missingness.csv"

MORTALITY_START = 2003
MORTALITY_END = 2015

# Mortality comparisons, matching policy_analysis.py.
COMPARISONS = {
    "FL": {"policy_year": 2010, "exclude_policy_year": True, "controls": ["PA", "CO", "OK"]},
    "WA": {"policy_year": 2012, "exclude_policy_year": False, "controls": ["UT", "CA", "CO"]},
}

THRESHOLDS = [0, 100_000, 250_000]


def load_mortality_panel():
    """Load mortality-window county-years with each county's average population."""
    df = pd.read_parquet(DATA_PATH)
    df = df[df["year"].between(MORTALITY_START, MORTALITY_END)].copy()

    assert not df.duplicated(["county_fips", "year"]).any()
    assert df["population"].gt(0).all()
    # overdose_reported is defined as overdose_deaths being present.
    assert df["overdose_reported"].eq(df["overdose_deaths"].notna()).all()

    df["avg_population"] = df.groupby("county_fips")["population"].transform("mean")
    return df


def summarize_state(df, treated, state, policy, threshold):
    """Coverage and reporting for one state, comparison and cutoff."""
    state_df = df[df["state_abbr"] == state]
    if policy["exclude_policy_year"]:
        state_df = state_df[state_df["year"] != policy["policy_year"]]

    kept = state_df[state_df["avg_population"] >= threshold]
    pre = kept[kept["year"] < policy["policy_year"]]
    post = kept[kept["year"] >= policy["policy_year"]]

    return {
        "comparison": treated,
        "state": state,
        "role": "Treated" if state == treated else "Control",
        "policy_year": policy["policy_year"],
        "min_avg_population": threshold,
        "counties_kept": kept["county_fips"].nunique(),
        "counties_total": state_df["county_fips"].nunique(),
        "population_coverage": kept["population"].sum() / state_df["population"].sum(),
        "reported_share_pre": pre["overdose_reported"].mean(),
        "reported_share_post": post["overdose_reported"].mean(),
        "missing_county_years": int((~kept["overdose_reported"]).sum()),
        "county_years": len(kept),
    }


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_mortality_panel()

    rows = [
        summarize_state(df, treated, state, policy, threshold)
        for treated, policy in COMPARISONS.items()
        for state in [treated] + policy["controls"]
        for threshold in THRESHOLDS
    ]
    summary = pd.DataFrame(rows)
    summary["reporting_change"] = summary["reported_share_post"] - summary["reported_share_pre"]
    summary.round(3).to_csv(OUTPUT_PATH, index=False)

    pct = "{:.0%}".format
    print("\n=== Mortality reporting by county-size cutoff ===")
    print(
        summary.drop(columns=["policy_year"]).to_string(
            index=False,
            formatters={
                "population_coverage": pct,
                "reported_share_pre": pct,
                "reported_share_post": pct,
                "reporting_change": "{:+.0%}".format,
            },
        )
    )

    main_sample = df[df["avg_population"] >= 250_000]
    for state in ["WA", "OK", "UT"]:
        names = sorted(main_sample.loc[main_sample["state_abbr"] == state, "county_name"].unique())
        print(f"\n{state} counties in main sample: {', '.join(names)}")

    print(f"\nSaved {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
