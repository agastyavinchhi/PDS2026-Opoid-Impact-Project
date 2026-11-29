"""Diagnose pre-policy trends for provisional DiD control groups.

This script calculates annual treated-control gaps, their fitted
linear slopes, and descriptive measures of gap stability.

These diagnostics cannot prove the parallel trends assumption.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "merged_county_year.parquet"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

POLICIES = {
    "FL": {
        "year": 2010,
        "controls": {
            "shipments": {
                "Main": ["PA", "DE", "TN"],
                "Alternative": ["PA", "RI", "DE"],
            },
            "mortality": {
                "Main": ["PA", "CO", "OK"],
                "Alternative": ["PA", "OK", "DE"],
            },
        },
    },
    "WA": {
        "year": 2012,
        "controls": {
            "shipments": {
                "Main": ["AZ", "UT", "CA"],
                "Alternative": ["AZ", "CA", "CO"],
            },
            "mortality": {
                "Main": ["UT", "CA", "CO"],
                "Alternative": ["AZ", "CA", "CO"],
            },
        },
    },
}

MORTALITY_THRESHOLD = 250_000


def load_data():
    """Load panel and assign fixed mortality population eligibility."""
    df = pd.read_parquet(DATA_PATH)

    assert not df.duplicated(["county_fips", "year"]).any()
    assert df["population"].gt(0).all()

    reference = df[df["year"].between(2003, 2015)]

    avg_population = (
        reference.groupby("county_fips")["population"].mean().rename("avg_population")
    )

    return df.join(avg_population, on="county_fips")


def group_year_rates(df, treated, controls, outcome, policy_year):
    """Calculate population-weighted pre-policy group-year rates."""
    start_year = 2006 if outcome == "shipments" else 2003

    sample = df[
        df["state_abbr"].isin([treated] + controls)
        & df["year"].between(start_year, policy_year - 1)
    ].copy()

    if outcome == "shipments":
        sample = sample[sample["mme"].notna()].copy()
        sample["numerator"] = sample["mme"]
        multiplier = 1
    else:
        sample = sample[
            sample["avg_population"].ge(MORTALITY_THRESHOLD)
            & sample["overdose_deaths"].notna()
        ].copy()
        sample["numerator"] = sample["overdose_deaths"]
        multiplier = 100_000

    sample["group"] = np.where(
        sample["state_abbr"] == treated,
        "Treated",
        "Control",
    )

    yearly = (
        sample.groupby(["group", "year"])
        .agg(
            total_outcome=("numerator", "sum"),
            total_population=("population", "sum"),
        )
        .reset_index()
    )

    yearly["rate"] = yearly["total_outcome"] / yearly["total_population"] * multiplier

    return yearly


def calculate_gaps(yearly):
    """Calculate the annual treated-minus-control gap."""
    wide = yearly.pivot(
        index="year",
        columns="group",
        values="rate",
    ).sort_index()

    if (
        "Treated" not in wide.columns
        or "Control" not in wide.columns
        or wide.isna().any().any()
    ):
        raise ValueError("Incomplete pre-policy group-year rates.")

    gaps = wide.reset_index()

    gaps["gap"] = gaps["Treated"] - gaps["Control"]
    gaps["centered_gap"] = gaps["gap"] - gaps["gap"].mean()

    return gaps


def summarize_trends(gaps, treated, outcome, scenario, controls):
    """Summarize gap stability and fitted linear trends."""
    years = gaps["year"].to_numpy(dtype=float)
    differences = gaps["gap"].to_numpy(dtype=float)

    if len(years) < 3:
        raise ValueError("At least three pre-policy years are required.")

    slope = np.polyfit(years - years[0], differences, 1)[0]

    centered_rmse = np.sqrt(np.mean((differences - differences.mean()) ** 2))

    treated_mean = abs(gaps["Treated"].mean())

    return {
        "treated_state": treated,
        "outcome": outcome,
        "scenario": scenario,
        "controls": ", ".join(controls),
        "pre_years": len(gaps),
        "first_year": int(gaps["year"].min()),
        "last_year": int(gaps["year"].max()),
        "first_gap": differences[0],
        "last_gap": differences[-1],
        "gap_change": differences[-1] - differences[0],
        "gap_slope_per_year": slope,
        "gap_rmse": centered_rmse,
        "normalized_rmse": centered_rmse / max(treated_mean, 1e-9),
    }


def plot_gaps(comparisons, treated, outcome, policy_year):
    """Plot annual pre-policy gaps for main and alternative controls."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for scenario, gaps in comparisons.items():
        ax.plot(
            gaps["year"],
            gaps["gap"],
            marker="o",
            linewidth=2.5,
            label=f"{scenario} controls",
        )

    ax.axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=1,
    )

    ylabel = (
        "Treated - Control (MME per capita)"
        if outcome == "shipments"
        else "Treated - Control (deaths per 100k)"
    )

    ax.set_title(
        f"{treated}: Pre-policy {outcome.title()} Gaps\n" f"Policy year: {policy_year}"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    output = FIGURE_DIR / f"{treated}_{outcome}_parallel_trends.png"

    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"Saved: {output}")


def main():
    """Run pre-policy gap diagnostics for all four analyses."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    results = []
    gap_tables = []

    for treated, policy in POLICIES.items():
        for outcome, scenarios in policy["controls"].items():
            comparisons = {}

            for scenario, controls in scenarios.items():
                yearly = group_year_rates(
                    df,
                    treated,
                    controls,
                    outcome,
                    policy["year"],
                )

                gaps = calculate_gaps(yearly)

                expected_years = policy["year"] - (
                    2006 if outcome == "shipments" else 2003
                )

                if len(gaps) != expected_years:
                    raise ValueError(
                        f"Incomplete pre-period: " f"{treated}, {outcome}, {scenario}"
                    )

                comparisons[scenario] = gaps

                result = summarize_trends(
                    gaps,
                    treated,
                    outcome,
                    scenario,
                    controls,
                )
                results.append(result)

                gaps_output = gaps.copy()
                gaps_output.insert(0, "treated_state", treated)
                gaps_output.insert(1, "outcome", outcome)
                gaps_output.insert(2, "scenario", scenario)

                gap_tables.append(gaps_output)

            plot_gaps(
                comparisons,
                treated,
                outcome,
                policy["year"],
            )

    summary = pd.DataFrame(results)
    all_gaps = pd.concat(gap_tables, ignore_index=True)

    summary.to_csv(
        TABLE_DIR / "parallel_trends_diagnostics.csv",
        index=False,
    )

    all_gaps.to_csv(
        TABLE_DIR / "parallel_trends_yearly_gaps.csv",
        index=False,
    )

    print("\n=== Parallel Trends Diagnostics ===")
    print(
        summary[
            [
                "treated_state",
                "outcome",
                "scenario",
                "pre_years",
                "gap_change",
                "gap_slope_per_year",
                "normalized_rmse",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nParallel trends diagnostics complete.")


if __name__ == "__main__":
    main()
