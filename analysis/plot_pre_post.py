"""Generate pre-post figures for the project appendix.

Figures use the same annual treated-state rates and descriptive
standard errors as the existing policy-effect visualizations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

POLICIES = {
    "FL": 2010,
    "WA": 2012,
}

OUTCOMES = ["shipments", "mortality"]


def plot_pre_post(state, outcome, policy_year):
    """Plot treated-state annual outcomes before and after policy."""
    input_path = TABLE_DIR / f"{state}_{outcome}_policy_effect.csv"

    df = pd.read_csv(input_path)

    treated = df[df["group"] == "Treated"].sort_values("year").copy()

    if treated.empty:
        raise ValueError(f"No treated-state data: {state}, {outcome}")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        treated["year"],
        treated["rate"],
        color="tab:blue",
        marker="o",
        linewidth=2.5,
        label="Treated state",
    )

    ax.fill_between(
        treated["year"],
        treated["rate"] - treated["se"],
        treated["rate"] + treated["se"],
        color="tab:blue",
        alpha=0.20,
        label="Descriptive ±1 SE",
    )

    ax.axvline(
        policy_year,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Policy year",
    )

    if state == "FL":
        ax.axvspan(
            2009.5,
            2010.5,
            color="gray",
            alpha=0.08,
        )

    pre = treated[treated["year"] < policy_year]
    post = treated[treated["year"] >= policy_year]

    pre_mean = pre["rate"].mean()
    post_mean = post["rate"].mean()
    change = post_mean - pre_mean

    ylabel = (
        "MME per capita"
        if outcome == "shipments"
        else "Reported overdose deaths per 100k"
    )

    ax.set_title(f"{state}: Pre-Post {outcome.title()}\n" f"Mean change: {change:+.2f}")

    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    output = FIGURE_DIR / f"{state}_{outcome}_pre_post.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    return {
        "state": state,
        "outcome": outcome,
        "pre_mean": pre_mean,
        "post_mean": post_mean,
        "pre_post_change": change,
        "pre_years": len(pre),
        "post_years": len(post),
    }


def main():
    """Generate the four required pre-post appendix figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for state, policy_year in POLICIES.items():
        for outcome in OUTCOMES:
            result = plot_pre_post(state, outcome, policy_year)
            results.append(result)

            print(f"Saved: {state}_{outcome}_pre_post.png")

    summary = pd.DataFrame(results)

    summary.to_csv(
        TABLE_DIR / "pre_post_summary.csv",
        index=False,
    )

    print("\n=== Pre-Post Summary ===")
    print(summary.round(3).to_string(index=False))

    print("\nAll pre-post figures generated.")


if __name__ == "__main__":
    main()
