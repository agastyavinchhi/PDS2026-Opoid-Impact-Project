# Opioid Policy Impact Analysis

## Project Overview

This project examines the impact of opioid control policies in Florida (2010) and Washington (2012) on two outcomes:

- Prescription opioid shipments, measured in Morphine Milligram Equivalents (MME) per capita.
- Reported drug overdose mortality, measured as deaths per 100,000 residents.

We use county-level annual data to conduct pre-post comparisons and difference-in-differences (DiD) analyses, comparing policy states with selected control states.

This project was developed for the Practical Data Science course at Duke University.

## Data Sources

| Dataset | Years | Purpose |
|---|---|---|
| DEA ARCOS opioid shipments | 2006–2019 | County-level opioid distribution |
| CDC Vital Statistics mortality | 2003–2015 | County-level overdose deaths |
| U.S. Census population estimates | 2000–2019 | Population denominators |

The datasets are cleaned and merged using county identifiers and years.

The resulting analytical panel is stored in `merged_county_year.parquet`.

## Data Preparation

The data preparation pipeline includes:

- Standardizing county names and FIPS identifiers.
- Cleaning population, shipment, and mortality datasets.
- Matching ARCOS county records to Census county identifiers.
- Merging the datasets into a county-year panel.
- Validating population values, merge coverage, and missing observations.

Missing mortality counts are not automatically replaced with zero. The primary mortality analysis uses counties with average populations of at least 250,000 during 2003–2015 to reduce reporting suppression.

## Methodology

### Pre-Post Analysis

We compare the average outcome in each treated state before and after its opioid policy change.

### Difference-in-Differences

We compare the treated state's pre-post change with the corresponding change in a combined control group.

The analysis uses population-weighted annual rates.

Control states were selected using pre-policy trends and mortality data availability. These groups are provisional and may be affected by other policy changes.

| Analysis | Control States |
|---|---|
| Florida Shipments | Pennsylvania, Delaware, Maine |
| Florida Mortality | Pennsylvania, Colorado, Oklahoma |
| Washington Shipments | Arizona, Utah, California |
| Washington Mortality | Utah, California, Colorado |

The primary analysis ends in 2015. Florida's 2010 transition year is excluded from the primary comparisons.

## Preliminary Results

| State | Outcome | Pre-Post Change | DiD Estimate |
|---|---|---:|---:|
| Florida | Shipments | -87.238 | -485.232 |
| Florida | Mortality | -0.213 | -5.492 |
| Washington | Shipments | +0.624 | -64.630 |
| Washington | Mortality | +0.514 | -1.035 |

Shipments are measured in MME per capita. Mortality is measured in reported overdose deaths per 100,000 residents.

All four descriptive DiD estimates are negative, indicating lower relative changes in treated states compared with their selected control groups.

These results should not be interpreted as definitive causal effects.

## Reproducing the Analysis

Install the required Python packages:

```bash
python -m pip install pandas numpy pyarrow matplotlib statsmodels
```

From the repository root, with `merged_county_year.parquet` available, run:

```bash
python analysis/mortality_sample_validation.py
python analysis/select_control_states.py
python analysis/policy_analysis.py
python analysis/regression_did.py
python analysis/parallel_trends_diagnostics.py
python analysis/plot_policy_effects.py
python analysis/plot_pre_post.py
```

`mortality_sample_validation.py` writes `results/tables/mortality_missingness.csv`, which documents suppressed mortality data and the county-size cutoff for every treated and control state.

The drug breakdown needs the raw `arcos_all.zip` in the repository root. Its first run scans the full file (slow) and caches the result in `results/tables/mme_by_drug_state_year.csv`:

```bash
python analysis/drug_inventory.py
```

The scripts generate analysis tables and figures under:

- `results/tables/`
- `results/figures/`

## Visualizations

The main policy-effect figures are:

- `FL_shipments_policy_effect.png`
- `FL_mortality_policy_effect.png`
- `WA_shipments_policy_effect.png`
- `WA_mortality_policy_effect.png`

Pre-post figures and supporting parallel-trends diagnostics are also available in `results/figures/`.

Each figure shows population-weighted annual averages with linear trends fitted separately before and after the policy, shaded with 95% confidence bands. Main figures also report the regression DiD estimate and its 95% confidence interval from `regression_did.py`, so run that script before the plotting scripts.

## Limitations

Several limitations affect the interpretation of our results:

- The parallel trends assumption may not hold perfectly.
- Mortality data may be affected by complete or partial suppression.
- Other opioid-related policies may have been implemented during the study period.
- Florida's policy intervention involved multiple regulatory changes.
- The limited number of comparison states restricts statistical inference.

Our findings should therefore be viewed as descriptive estimates of relative changes, rather than definitive evidence of causal policy effects.

## Team Collaboration

The project was developed collaboratively using GitHub branches, pull requests, and code reviews. Data cleaning, integration, validation, and analysis are organized into reproducible Python scripts.