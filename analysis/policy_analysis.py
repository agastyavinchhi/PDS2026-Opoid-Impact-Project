"""Preliminary pre-post and difference-in-differences analysis.

Control groups are provisional and require policy-background review.
Reported mortality rates may be affected by partial suppression.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "merged_county_year.parquet"
OUTPUT_DIR = ROOT / "results" / "tables"

POLICIES = {
    "FL": {
        "policy_year": 2010,
        "exclude_policy_year": True,
        "controls": {
            "shipments": ["PA", "DE", "TN"],
            "mortality": ["PA", "CO", "OK"],
        },
    },
    "WA": {
        "policy_year": 2012,
        "exclude_policy_year": False,
        "controls": {
            "shipments": ["AZ", "UT", "CA"],
            "mortality": ["UT", "CA", "CO"],
        },
    },
}

MORTALITY_THRESHOLD = 250_000


def load_data():
    """Load the panel and calculate fixed mortality eligibility."""
    df = pd.read_parquet(DATA_PATH)

    assert not df.duplicated(["county_fips", "year"]).any()
    assert df["population"].gt(0).all()

    mortality_years = df[df["year"].between(2003, 2015)]

    avg_population = (
        mortality_years.groupby("county_fips")["population"]
        .mean()
        .rename("avg_population")
    )

    return df.join(avg_population, on="county_fips")


def prepare_sample(df, treated, outcome):
    """Select treated and control counties for one outcome."""
    policy = POLICIES[treated]
    controls = policy["controls"][outcome]

    sample = df[df["state_abbr"].isin([treated] + controls)].copy()

    if outcome == "shipments":
        sample = sample[
            sample["year"].between(2006, 2015) & sample["mme"].notna()
        ].copy()

        sample["outcome_count"] = sample["mme"]
        multiplier = 1

    else:
        sample = sample[
            sample["year"].between(2003, 2015)
            & sample["avg_population"].ge(MORTALITY_THRESHOLD)
            & sample["overdose_deaths"].notna()
        ].copy()

        sample["outcome_count"] = sample["overdose_deaths"]
        multiplier = 100_000

    sample["group"] = (
        sample["state_abbr"].eq(treated).map({True: "Treated", False: "Control"})
    )

    sample["period"] = sample["year"].apply(
        lambda year: "Pre" if year < policy["policy_year"] else "Post"
    )

    if policy["exclude_policy_year"]:
        sample = sample[sample["year"] != policy["policy_year"]].copy()

    return sample, multiplier


def aggregate_group_year(sample, multiplier):
    """Calculate population-weighted rates for each group and year."""
    summary = (
        sample.groupby(["group", "period", "year"])
        .agg(
            total_outcome=("outcome_count", "sum"),
            total_population=("population", "sum"),
            county_count=("county_fips", "nunique"),
        )
        .reset_index()
    )

    summary["rate"] = (
        summary["total_outcome"] / summary["total_population"] * multiplier
    )

    return summary


def calculate_did(summary, treated, outcome):
    """Calculate a descriptive two-period difference-in-differences."""
    period_means = summary.groupby(["group", "period"])["rate"].mean().unstack()

    required_groups = {"Treated", "Control"}
    required_periods = {"Pre", "Post"}

    if not required_groups.issubset(
        period_means.index
    ) or not required_periods.issubset(period_means.columns):
        raise ValueError(f"Incomplete DiD sample: {treated}, {outcome}")

    treated_change = (
        period_means.loc["Treated", "Post"] - period_means.loc["Treated", "Pre"]
    )

    control_change = (
        period_means.loc["Control", "Post"] - period_means.loc["Control", "Pre"]
    )

    return {
        "treated_state": treated,
        "outcome": outcome,
        "treated_pre": period_means.loc["Treated", "Pre"],
        "treated_post": period_means.loc["Treated", "Post"],
        "control_pre": period_means.loc["Control", "Pre"],
        "control_post": period_means.loc["Control", "Post"],
        "treated_change": treated_change,
        "control_change": control_change,
        "did_estimate": treated_change - control_change,
    }


def main():
    """Run the four preliminary policy-outcome comparisons."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    results = []

    for treated in POLICIES:
        for outcome in ["shipments", "mortality"]:
            sample, multiplier = prepare_sample(df, treated, outcome)

            summary = aggregate_group_year(sample, multiplier)

            result = calculate_did(summary, treated, outcome)

            results.append(result)

            output = OUTPUT_DIR / f"{treated}_{outcome}_did_yearly.csv"
            summary.to_csv(output, index=False)

            print(f"\n{treated} - {outcome.upper()}")
            print(f"Controls: {POLICIES[treated]['controls'][outcome]}")
            print(f"County-years used: {len(sample):,}")
            print(f"Treated change: {result['treated_change']:.3f}")
            print(f"Control change: {result['control_change']:.3f}")
            print(f"DiD estimate: {result['did_estimate']:.3f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "preliminary_did_results.csv",
        index=False,
    )

    print("\n=== Preliminary DiD Summary ===")
    print(
        results_df[
            [
                "treated_state",
                "outcome",
                "treated_change",
                "control_change",
                "did_estimate",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    print("\nPreliminary analysis complete.")


if __name__ == "__main__":
    main()
