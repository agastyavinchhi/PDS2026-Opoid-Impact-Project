"""Generate pre-post figures for the project appendix.

Figures use the same annual treated-state rates, fitted trends and
95% confidence bands as the policy-effect figures (run
plot_policy_effects.py first).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_policy_effects import (
    STATE_NAMES,
    UNITS,
    Y_LABELS,
    add_figure_note,
    add_policy_markers,
    format_estimate,
    plot_annual_trends,
)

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

    fig, ax = plt.subplots(figsize=(10, 6.5))

    name = STATE_NAMES[state]
    plot_annual_trends(ax, treated, policy_year, "tab:blue", name)
    add_policy_markers(ax, state, policy_year)

    pre = treated[treated["year"] < policy_year]
    post = treated[treated["year"] >= policy_year]

    pre_mean = pre["rate"].mean()
    post_mean = post["rate"].mean()
    change = post_mean - pre_mean

    measure = "opioid shipments" if outcome == "shipments" else "drug overdose deaths"
    ax.set_title(
        f"{name}: {measure} before and after the {policy_year} policy (no comparison states)\n"
        f"Average {format_estimate(pre_mean, outcome)} before vs. "
        f"{format_estimate(post_mean, outcome)} after ({UNITS[outcome]})",
        fontsize=11.5,
    )

    ax.set_xlabel("Year")
    ax.set_ylabel(Y_LABELS[outcome])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    add_figure_note(fig, state, outcome)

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
