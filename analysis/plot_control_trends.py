"""Plot pre-policy outcome trends for potential control states."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

POLICIES = {
    "FL": {
        "year": 2010,
        "candidates": ["CO", "OK", "OH", "PA"],
    },
    "WA": {
        "year": 2012,
        "candidates": ["AZ", "UT", "CA", "CO", "TN"],
    },
}

OUTCOMES = {
    "shipments": {
        "file": "state_year_shipments.csv",
        "column": "mme_per_capita",
        "start_year": 2006,
        "ylabel": "MME per capita",
    },
    "mortality": {
        "file": "state_year_mortality.csv",
        "column": "observed_death_rate_100k",
        "start_year": 2003,
        "ylabel": "Reported overdose deaths per 100k",
    },
}


def plot_pre_policy_trends(df, treated, policy, outcome, config):
    """Compare a treated state's pre-policy trend with candidates."""
    policy_year = policy["year"]
    states = [treated] + policy["candidates"]

    subset = df[
        df["state_abbr"].isin(states)
        & df["year"].between(config["start_year"], policy_year - 1)
    ].copy()

    fig, ax = plt.subplots(figsize=(10, 6))

    for state in states:
        state_data = subset[subset["state_abbr"] == state].sort_values("year")

        ax.plot(
            state_data["year"],
            state_data[config["column"]],
            marker="o",
            linewidth=3 if state == treated else 1.5,
            label=f"{state} (treated)" if state == treated else state,
        )

    ax.set_title(f"{treated}: Pre-policy {outcome.title()} Trends")
    ax.set_xlabel("Year")
    ax.set_ylabel(config["ylabel"])
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    output = FIGURE_DIR / f"{treated}_{outcome}_pre_trends.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Saved: {output}")


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    for outcome, config in OUTCOMES.items():
        df = pd.read_csv(TABLE_DIR / config["file"])

        for treated, policy in POLICIES.items():
            plot_pre_policy_trends(df, treated, policy, outcome, config)

    print("\nAll pre-policy trend plots generated.")


if __name__ == "__main__":
    main()
