"""Plot preliminary policy effects with descriptive standard error bands.

Rates are population-weighted across observed counties.
SE bands describe county-level variability, not uncertainty in the
state-level causal difference-in-differences estimate.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "merged_county_year.parquet"
FIGURE_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"

POLICIES = {
    "FL": {
        "year": 2010,
        "controls": {
            "shipments": ["PA", "DE", "ME"],
            "mortality": ["PA", "CO", "OK"],
        },
    },
    "WA": {
        "year": 2012,
        "controls": {
            "shipments": ["AZ", "UT", "CA"],
            "mortality": ["UT", "CA", "CO"],
        },
    },
}

MORTALITY_THRESHOLD = 250_000


def load_data():
    """Load panel and calculate fixed mortality sample eligibility."""
    df = pd.read_parquet(DATA_PATH)

    assert not df.duplicated(["county_fips", "year"]).any()
    assert df["population"].gt(0).all()

    reference = df[df["year"].between(2003, 2015)]

    avg_pop = (
        reference.groupby("county_fips")["population"].mean().rename("avg_population")
    )

    return df.join(avg_pop, on="county_fips")


def prepare_data(df, treated, outcome):
    """Apply the same main-sample rules as the preliminary DiD."""
    policy = POLICIES[treated]
    states = [treated] + policy["controls"][outcome]

    data = df[df["state_abbr"].isin(states)].copy()

    if outcome == "shipments":
        data = data[data["year"].between(2006, 2015) & data["mme"].notna()].copy()

        data["rate"] = data["mme"] / data["population"]
        multiplier = 1

    else:
        data = data[
            data["year"].between(2003, 2015)
            & data["avg_population"].ge(MORTALITY_THRESHOLD)
            & data["overdose_deaths"].notna()
        ].copy()

        data["rate"] = data["overdose_deaths"] / data["population"] * 100_000
        multiplier = 100_000

    data["group"] = np.where(
        data["state_abbr"] == treated,
        "Treated",
        "Control",
    )

    # Florida's 2010 policy year is excluded from the main analysis.
    if treated == "FL":
        data = data[data["year"] != 2010].copy()

    return data, multiplier


def summarize_year(group):
    """Calculate a weighted rate and an approximate county-level SE."""
    population = group["population"].to_numpy(dtype=float)
    rates = group["rate"].to_numpy(dtype=float)

    weights = population / population.sum()
    mean_rate = np.sum(weights * rates)

    n = len(group)

    # This approximation treats counties as independent sampling units.
    # It must not be interpreted as a state-clustered causal SE.
    if n > 1:
        se = np.sqrt(n / (n - 1) * np.sum(weights**2 * (rates - mean_rate) ** 2))
    else:
        se = np.nan

    return pd.Series(
        {
            "rate": mean_rate,
            "se": se,
            "counties": n,
            "population": population.sum(),
        }
    )


def plot_effect(df, treated, outcome):
    """Plot yearly treated and control rates with one-SE bands."""
    policy = POLICIES[treated]
    data, _ = prepare_data(df, treated, outcome)

    summary = (
        data.groupby(["group", "year"])
        .apply(summarize_year, include_groups=False)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for group in ["Treated", "Control"]:
        series = summary[summary["group"] == group].sort_values("year")

        color = "tab:blue" if group == "Treated" else "tab:orange"

        ax.plot(
            series["year"],
            series["rate"],
            marker="o",
            linewidth=2.5,
            color=color,
            label=group,
        )

        ax.fill_between(
            series["year"],
            series["rate"] - series["se"],
            series["rate"] + series["se"],
            color=color,
            alpha=0.20,
            label=f"{group} ±1 SE",
        )

    ax.axvline(
        policy["year"],
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Policy year",
    )

    if treated == "FL":
        ax.axvspan(
            2009.5,
            2010.5,
            color="gray",
            alpha=0.08,
        )

    ylabel = (
        "MME per capita"
        if outcome == "shipments"
        else "Reported overdose deaths per 100k"
    )

    ax.set_title(
        f"{treated}: {outcome.title()} Before and After Policy\n"
        f"Controls: {', '.join(policy['controls'][outcome])}"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    figure_path = FIGURE_DIR / f"{treated}_{outcome}_policy_effect.png"
    table_path = TABLE_DIR / f"{treated}_{outcome}_policy_effect.csv"

    fig.savefig(figure_path, dpi=200)
    plt.close(fig)

    summary.to_csv(table_path, index=False)

    print(f"Saved: {figure_path}")
    print(f"Saved: {table_path}")


def main():
    """Generate the four preliminary policy-effect figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    for treated in POLICIES:
        for outcome in ["shipments", "mortality"]:
            plot_effect(df, treated, outcome)

    print("\nAll policy-effect plots generated.")


if __name__ == "__main__":
    main()
