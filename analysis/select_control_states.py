"""Screen potential control states using pre-policy trends and data coverage."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "merged_county_year.parquet"
OUTPUT_DIR = ROOT / "results" / "tables"

POLICIES = {"FL": 2010, "WA": 2012}
MORTALITY_THRESHOLD = 250_000

# These are screening years, not the final DiD analysis windows.
SHIPMENT_START = 2006
MORTALITY_START = 2003


def load_panel():
    """Load and validate the merged county-year panel."""
    df = pd.read_parquet(DATA_PATH)

    assert not df.duplicated(["county_fips", "year"]).any()
    assert df["population"].gt(0).all()

    mortality_years = df[df["year"].between(2003, 2015)]
    avg_population = (
        mortality_years.groupby("county_fips")["population"]
        .mean()
        .rename("avg_population")
    )

    df = df.join(avg_population, on="county_fips")
    return df


def build_state_year_summary(df):
    """Create comparable state-year shipments and mortality summaries."""
    # Shipments use all available counties.
    shipments = df[df["year"].between(2006, 2019)].copy()

    shipment_summary = (
        shipments.groupby(["state_abbr", "year"])
        .agg(
            total_mme=("mme", "sum"),
            total_population=("population", "sum"),
        )
        .reset_index()
    )

    shipment_summary["mme_per_capita"] = (
        shipment_summary["total_mme"] / shipment_summary["total_population"]
    )

    # Mortality uses a fixed sample of counties with average pop >= 250k.
    mortality = df[
        df["year"].between(2003, 2015) & df["avg_population"].ge(MORTALITY_THRESHOLD)
    ].copy()

    mortality["reported_population"] = mortality["population"].where(
        mortality["overdose_reported"], 0
    )
    mortality["reported_deaths"] = mortality["overdose_deaths"].fillna(0)

    mortality_summary = (
        mortality.groupby(["state_abbr", "year"])
        .agg(
            eligible_counties=("county_fips", "nunique"),
            reported_counties=("overdose_reported", "sum"),
            eligible_population=("population", "sum"),
            reported_population=("reported_population", "sum"),
            reported_deaths=("reported_deaths", "sum"),
        )
        .reset_index()
    )

    mortality_summary["report_rate"] = (
        mortality_summary["reported_counties"] / mortality_summary["eligible_counties"]
    )
    mortality_summary["population_report_rate"] = (
        mortality_summary["reported_population"]
        / mortality_summary["eligible_population"]
    )

    # The denominator includes only counties with observed mortality.
    # This is not an estimate of the complete state mortality rate.
    mortality_summary["observed_death_rate_100k"] = (
        mortality_summary["reported_deaths"]
        / mortality_summary["reported_population"].replace(0, np.nan)
        * 100_000
    )

    return shipment_summary, mortality_summary


def trend_slope(values):
    """Estimate a linear annual trend from a state-year series."""
    values = values.dropna(subset=["year", "value"]).sort_values("year")

    if len(values) < 3:
        return np.nan

    return np.polyfit(values["year"], values["value"], 1)[0]


def screen_controls(summary, treated_state, policy_year, outcome, start_year):
    """Compare pre-policy levels and slopes against the treated state."""
    pre = summary[summary["year"].between(start_year, policy_year - 1)].copy()

    rows = []
    required_years = policy_year - start_year

    for state, group in pre.groupby("state_abbr"):
        series = group[["year", outcome]].rename(columns={outcome: "value"})

        observed = series.dropna(subset=["value"])
        if observed["year"].nunique() != required_years:
            continue

        rows.append(
            {
                "state": state,
                "pre_mean": observed["value"].mean(),
                "pre_slope": trend_slope(observed),
                "years": len(observed),
            }
        )

    comparison = pd.DataFrame(rows)

    if comparison.empty or treated_state not in comparison["state"].values:
        print(f"No complete pre-policy series for {treated_state}: {outcome}")
        return pd.DataFrame()

    target = comparison.loc[comparison["state"] == treated_state].iloc[0]

    comparison["level_difference"] = (comparison["pre_mean"] - target["pre_mean"]).abs()

    comparison["slope_difference"] = (
        comparison["pre_slope"] - target["pre_slope"]
    ).abs()

    # Relative scaling prevents high-volume outcomes from dominating.
    level_scale = max(abs(target["pre_mean"]), 1e-9)
    slope_scale = max(abs(target["pre_slope"]), level_scale * 0.05)

    comparison["screening_score"] = (
        comparison["level_difference"] / level_scale
        + comparison["slope_difference"] / slope_scale
    )

    comparison = comparison[~comparison["state"].isin(["FL", "WA"])].copy()

    return comparison.sort_values("screening_score")


def main():
    df = load_panel()
    shipment_summary, mortality_summary = build_state_year_summary(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    shipment_summary.to_csv(OUTPUT_DIR / "state_year_shipments.csv", index=False)
    mortality_summary.to_csv(OUTPUT_DIR / "state_year_mortality.csv", index=False)

    for state, year in POLICIES.items():
        print(f"\n{'=' * 60}")
        print(f"Control State Screening: {state}, policy year {year}")
        print(f"{'=' * 60}")

        shipments = screen_controls(
            shipment_summary, state, year, "mme_per_capita", SHIPMENT_START
        )

        mortality = screen_controls(
            mortality_summary, state, year, "observed_death_rate_100k", MORTALITY_START
        )

        if not shipments.empty:
            print("\nTop 10 candidates: pre-policy shipments")
            print(shipments.head(10).to_string(index=False))
            shipments.to_csv(
                OUTPUT_DIR / f"{state}_shipment_candidates.csv", index=False
            )

        if not mortality.empty:
            print("\nTop 10 candidates: pre-policy mortality")
            print(mortality.head(10).to_string(index=False))
            mortality.to_csv(
                OUTPUT_DIR / f"{state}_mortality_candidates.csv", index=False
            )

    print("\nScreening complete. Control states are not finalized.")


if __name__ == "__main__":
    main()
