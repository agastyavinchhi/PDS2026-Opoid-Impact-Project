"""Validate mortality reporting coverage for large counties.

Uses the merged county-year panel to examine mortality reporting
before and after the Florida and Washington opioid policies.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "merged_county_year.parquet"

MORTALITY_START = 2003
MORTALITY_END = 2015

POLICY_YEARS = {
    "FL": 2010,
    "WA": 2012,
}

POPULATION_THRESHOLDS = [100_000, 250_000]


def load_mortality_panel():
    """Load county-year observations within mortality coverage."""
    df = pd.read_parquet(DATA_PATH)

    df = df[df["year"].between(MORTALITY_START, MORTALITY_END)].copy()

    assert not df.duplicated(["county_fips", "year"]).any()
    assert df["population"].gt(0).all()

    return df


def calculate_average_population(df):
    """Calculate each county's average population during 2003-2015."""
    avg_pop = (
        df.groupby("county_fips", as_index=False)["population"]
        .mean()
        .rename(columns={"population": "avg_population"})
    )

    return df.merge(
        avg_pop,
        on="county_fips",
        how="left",
        validate="many_to_one",
    )


def analyze_state(df, state, policy_year, threshold):
    """Summarize mortality reporting for a fixed county sample."""
    state_df = df[
        (df["state_abbr"] == state) & (df["avg_population"] >= threshold)
    ].copy()

    # Exclude Florida's 2010 transition year.
    if state == "FL":
        state_df = state_df[state_df["year"] != 2010].copy()

    state_df["period"] = state_df["year"].apply(
        lambda year: "Pre" if year < policy_year else "Post"
    )

    county_count = state_df["county_fips"].nunique()

    # Use the same years in the population coverage denominator.
    all_state = df[df["state_abbr"] == state].copy()
    if state == "FL":
        all_state = all_state[all_state["year"] != 2010]

    population_coverage = state_df["population"].sum() / all_state["population"].sum()

    report_rates = state_df.groupby("period")["overdose_reported"].mean().to_dict()

    return {
        "state": state,
        "threshold": threshold,
        "counties": county_count,
        "population_coverage": population_coverage,
        "pre_report_rate": report_rates.get("Pre", float("nan")),
        "post_report_rate": report_rates.get("Post", float("nan")),
        "missing_county_years": int(state_df["overdose_deaths"].isna().sum()),
    }


def main():
    df = load_mortality_panel()
    df = calculate_average_population(df)

    results = []

    for threshold in POPULATION_THRESHOLDS:
        for state, policy_year in POLICY_YEARS.items():
            results.append(analyze_state(df, state, policy_year, threshold))

    summary = pd.DataFrame(results)

    print("\n=== Mortality Sample Validation ===")
    print(
        summary.to_string(
            index=False,
            formatters={
                "population_coverage": "{:.1%}".format,
                "pre_report_rate": "{:.1%}".format,
                "post_report_rate": "{:.1%}".format,
            },
        )
    )

    print("\nValidation complete.")


if __name__ == "__main__":
    main()
