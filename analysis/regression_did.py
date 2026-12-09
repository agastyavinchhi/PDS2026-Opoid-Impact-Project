"""Regression difference-in-differences estimates with confidence intervals.

For each policy (FL 2010, WA 2012) and outcome (shipments, mortality),
fit a two-way fixed effects model on the county-year panel:

    rate_ct = county_c + year_t + beta * (treated_c x post_t) + error_ct

- county fixed effects absorb permanent differences between counties;
- year fixed effects absorb shocks common to all states in a year
  (national prescribing trends, the rising overdose epidemic);
- beta is the DiD estimate: the post-policy change in the treated state
  beyond the change in its control states.

Observations are weighted by county population, so beta is on the same
population-weighted scale as the descriptive DiD in policy_analysis.py.
Standard errors are clustered by county. Because each policy applies to
a whole state and there are only 3-4 states per comparison, these
intervals do not capture state-level shocks and should be read as a
lower bound on the true uncertainty.

Mortality is estimated on the main sample (counties averaging >= 250,000
residents) and, as a robustness check, on counties averaging >= 100,000.

Output: results/tables/regression_did_results.csv
"""

from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

from policy_analysis import POLICIES, load_data

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "results" / "tables"
OUTPUT_PATH = TABLE_DIR / "regression_did_results.csv"
DESCRIPTIVE_PATH = TABLE_DIR / "preliminary_did_results.csv"

SAMPLES = [
    ("shipments", "Main", None),
    ("mortality", "Main (>= 250k)", 250_000),
    ("mortality", "Robustness (>= 100k)", 100_000),
]


def build_sample(df, treated, outcome, min_avg_population):
    """County-year rows for one comparison, with the outcome as a rate."""
    policy = POLICIES[treated]
    states = [treated] + policy["controls"][outcome]
    sample = df[df["state_abbr"].isin(states)].copy()

    if outcome == "shipments":
        sample = sample[sample["year"].between(2006, 2015) & sample["mme"].notna()]
        sample["rate"] = sample["mme"] / sample["population"]
    else:
        sample = sample[
            sample["year"].between(2003, 2015)
            & sample["avg_population"].ge(min_avg_population)
            & sample["overdose_deaths"].notna()
        ]
        sample["rate"] = sample["overdose_deaths"] / sample["population"] * 100_000

    if policy["exclude_policy_year"]:
        sample = sample[sample["year"] != policy["policy_year"]]

    sample = sample.copy()
    sample["treated_post"] = (
        sample["state_abbr"].eq(treated) & sample["year"].ge(policy["policy_year"])
    ).astype(int)
    return sample


def fit_did(sample):
    """Two-way fixed effects DiD, population-weighted, county-clustered SEs."""
    model = smf.wls(
        "rate ~ treated_post + C(county_fips) + C(year)",
        data=sample,
        weights=sample["population"],
    )
    fit = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": pd.factorize(sample["county_fips"])[0]},
    )
    low, high = fit.conf_int().loc["treated_post"]
    return {
        "estimate": fit.params["treated_post"],
        "std_error": fit.bse["treated_post"],
        "ci_low": low,
        "ci_high": high,
        "p_value": fit.pvalues["treated_post"],
    }


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    descriptive = pd.read_csv(DESCRIPTIVE_PATH).set_index(["treated_state", "outcome"])

    rows = []
    for treated in POLICIES:
        for outcome, sample_name, cutoff in SAMPLES:
            sample = build_sample(df, treated, outcome, cutoff)
            rows.append(
                {
                    "treated_state": treated,
                    "outcome": outcome,
                    "sample": sample_name,
                    "controls": ", ".join(POLICIES[treated]["controls"][outcome]),
                    **fit_did(sample),
                    "counties": sample["county_fips"].nunique(),
                    "county_years": len(sample),
                    "descriptive_did": (
                        descriptive.loc[(treated, outcome), "did_estimate"]
                        if sample_name.startswith("Main")
                        else float("nan")
                    ),
                }
            )

    results = pd.DataFrame(rows)
    results.round(4).to_csv(OUTPUT_PATH, index=False)

    print("\n=== Regression DiD (95% CI, county-clustered SEs) ===")
    for row in results.itertuples():
        print(
            f"{row.treated_state} {row.outcome:<9} {row.sample:<21} "
            f"{row.estimate:8.1f}  [{row.ci_low:7.1f}, {row.ci_high:7.1f}]  "
            f"p={row.p_value:.3f}  n={row.county_years:,}  "
            f"descriptive={row.descriptive_did:.1f}"
        )
    print(f"\nSaved {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
