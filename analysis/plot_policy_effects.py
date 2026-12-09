"""Plot policy effects with fitted pre/post trends and 95% confidence bands.

Dots are population-weighted annual rates across observed counties.
Lines are linear trends fitted separately before and after each policy;
shaded bands are 95% confidence intervals for those fitted trends.
Each figure is labelled to stand on its own and reports the regression
DiD estimate from regression_did.py (run that script first).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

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

STATE_NAMES = {"FL": "Florida", "WA": "Washington"}

POLICY_LABELS = {
    "FL": "Florida policy changes begin (2010)",
    "WA": "Washington prescribing rules take effect (2012)",
}

# One-line takeaway for each main figure.
TITLES = {
    ("FL", "shipments"): "Florida's opioid shipments fell after 2010 while comparison states' kept rising",
    ("FL", "mortality"): "Overdose deaths rose much faster in comparison states than in Florida after 2010",
    ("WA", "shipments"): "Washington's opioid shipments changed little relative to comparison states after 2012",
    ("WA", "mortality"): "No clear change in Washington's overdose deaths relative to comparison states after 2012",
}

Y_LABELS = {
    "shipments": "Opioid shipments\n(morphine milligram equivalents per person)",
    "mortality": "Drug overdose deaths per 100,000 residents",
}

UNITS = {"shipments": "MME per person", "mortality": "deaths per 100,000"}

REGRESSION_PATH = TABLE_DIR / "regression_did_results.csv"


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


def plot_annual_trends(ax, series, policy_year, color, label):
    """Plot annual rates and a fitted linear trend with a 95% CI band per period."""
    ax.scatter(series["year"], series["rate"], color=color, s=36, zorder=3, label=label)

    before_policy = series["year"] < policy_year
    for period in (series[before_policy], series[~before_policy]):
        if len(period) < 3:
            continue
        fit = sm.OLS(period["rate"], sm.add_constant(period["year"])).fit()
        grid = np.linspace(period["year"].min(), period["year"].max(), 50)
        band = fit.get_prediction(sm.add_constant(grid)).summary_frame(alpha=0.05)
        ax.plot(grid, band["mean"], color=color, linewidth=2)
        ax.fill_between(
            grid, band["mean_ci_lower"], band["mean_ci_upper"], color=color, alpha=0.15
        )


def format_estimate(value, outcome):
    """Round estimates so they are not falsely precise."""
    return f"{value:,.0f}" if outcome == "shipments" else f"{value:,.1f}"


def add_figure_note(fig, treated, outcome, controls=None):
    """Explain marks, sample, and data sources at the bottom of the figure."""
    lines = [
        "Dots: population-weighted annual averages. Lines: linear trends fitted separately "
        "before and after the policy; shaded bands: 95% confidence intervals.",
    ]
    if outcome == "shipments":
        lines.append(
            "Shipments: DEA ARCOS sales of 14 opioids (mainly oxycodone, methadone, buprenorphine, "
            "fentanyl, hydrocodone, morphine)"
        )
        lines.append("to pharmacies, hospitals and practitioners, divided by county population (U.S. Census).")
    else:
        lines.append(
            "Mortality: CDC WONDER drug-poisoning deaths of all intents. Counties averaging at least "
            "250,000 residents (2003–2015), where"
        )
        lines.append("deaths are reported in nearly every year; small counties' counts are often suppressed.")
    if controls:
        lines.append(f"Comparison states: {controls}.")
    if treated == "FL":
        lines[-1] += " Florida's 2010 transition year is excluded."
    fig.text(0.02, 0.02, "\n".join(lines), fontsize=8.5, va="bottom", color="0.25")
    fig.tight_layout(rect=(0, 0.035 * (len(lines) + 1), 1, 1))


def add_policy_markers(ax, treated, policy_year):
    """Draw the policy line and, for Florida, the excluded transition year."""
    ax.axvline(
        policy_year,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label=POLICY_LABELS[treated],
    )
    if treated == "FL":
        ax.axvspan(2009.5, 2010.5, color="gray", alpha=0.12, label="2010 transition year (excluded)")


def regression_subtitle(treated, outcome):
    """Regression DiD estimate and 95% CI for the main sample."""
    results = pd.read_csv(REGRESSION_PATH)
    row = results[
        (results["treated_state"] == treated)
        & (results["outcome"] == outcome)
        & results["sample"].str.startswith("Main")
    ].iloc[0]
    est, low, high = (format_estimate(row[c], outcome) for c in ["estimate", "ci_low", "ci_high"])
    return (
        f"Difference-in-differences estimate: {est} {UNITS[outcome]} "
        f"(95% CI {low} to {high})"
    )


def plot_effect(df, treated, outcome):
    """Plot yearly treated and control rates and their fitted trends."""
    policy = POLICIES[treated]
    data, _ = prepare_data(df, treated, outcome)

    summary = (
        data.groupby(["group", "year"])
        .apply(summarize_year, include_groups=False)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6.5))

    controls = ", ".join(policy["controls"][outcome])
    labels = {
        "Treated": STATE_NAMES[treated],
        "Control": f"Comparison states ({controls})",
    }
    for group in ["Treated", "Control"]:
        series = summary[summary["group"] == group].sort_values("year")
        color = "tab:blue" if group == "Treated" else "tab:orange"
        plot_annual_trends(ax, series, policy["year"], color, labels[group])

    add_policy_markers(ax, treated, policy["year"])

    ax.set_title(
        f"{TITLES[(treated, outcome)]}\n{regression_subtitle(treated, outcome)}",
        fontsize=11.5,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(Y_LABELS[outcome])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    add_figure_note(fig, treated, outcome)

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
