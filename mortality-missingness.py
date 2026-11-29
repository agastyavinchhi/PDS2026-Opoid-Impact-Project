import pandas as pd

merged = pd.read_parquet("merged_county_year.parquet")

# Only county-years where CDC mortality data exists (2003-2015).
# Outside this range, missing deaths mean "no data", not "suppressed".
mort = merged[merged["mortality_in_coverage"]].copy()
print("County-years in mortality coverage:", len(mort))
print("Share with reported overdose deaths:", round(mort["overdose_reported"].mean(), 3))


# ---------------------------------------------------------------------
# Step 1: Is suppression concentrated in small counties?
# ---------------------------------------------------------------------
bins = [0, 25_000, 50_000, 100_000, 250_000, 500_000, float("inf")]
labels = ["<25k", "25k-50k", "50k-100k", "100k-250k", "250k-500k", "500k+"]
mort["pop_group"] = pd.cut(mort["population"], bins=bins, labels=labels)

summary = mort.groupby("pop_group", observed=True).agg(
    county_years=("county_fips", "size"),
    share_reported=("overdose_reported", "mean"),
    population=("population", "sum"),
)
summary["share_of_population"] = summary["population"] / summary["population"].sum()
summary = summary.drop(columns="population")

print("\nStep 1 - Reporting by county population size:")
print(summary.round(3).to_string())


# ---------------------------------------------------------------------
# Step 2: How many counties pass each threshold, by state?
# ---------------------------------------------------------------------
# Use one fixed population number per county (average over 2003-2015),
# so a county does not move in and out of the sample over time.
county_pop = mort.groupby(["county_fips", "state_abbr"], as_index=False)["population"].mean()

for threshold in [250_000, 100_000]:
    county_pop[f"above_{threshold // 1000}k"] = county_pop["population"] >= threshold

state_summary = county_pop.groupby("state_abbr").agg(
    counties=("county_fips", "size"),
    above_250k=("above_250k", "sum"),
    above_100k=("above_100k", "sum"),
)

# Share of each state's population living in the selected counties
for col in ["above_250k", "above_100k"]:
    covered = county_pop[county_pop[col]].groupby("state_abbr")["population"].sum()
    total = county_pop.groupby("state_abbr")["population"].sum()
    state_summary[f"pop_share_{col[6:]}"] = (covered / total).fillna(0).round(2)

print("\nStep 2 - Counties above each threshold, by state:")
print(state_summary.to_string())

print("\nFlorida and Washington:")
print(state_summary.loc[["FL", "WA"]].to_string())


# ---------------------------------------------------------------------
# Step 2b: Remaining missing values in the selected counties (FL and WA),
# before and after each policy
# ---------------------------------------------------------------------
policy_year = {"FL": 2010, "WA": 2012}
large = county_pop.loc[county_pop["above_250k"], "county_fips"]

for state, year in policy_year.items():
    sub = mort[(mort["state_abbr"] == state) & (mort["county_fips"].isin(large))].copy()
    sub["period"] = sub["year"].map(lambda y: "pre" if y < year else "post")
    print(f"\n{state} (policy year {year}), counties >= 250k:")
    print("  Counties:", sorted(sub["county_name"].unique()))
    print(sub.groupby("period")["overdose_reported"].agg(["size", "mean"])
          .rename(columns={"size": "county_years", "mean": "share_reported"})
          .round(3).to_string())