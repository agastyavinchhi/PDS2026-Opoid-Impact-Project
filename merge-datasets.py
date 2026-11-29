"""
Merge the three cleaned county-year datasets into one.

Inputs (repo root):
  - census_county_year.parquet     county_fips, state_name, county_name, year, population (2000-2019)
  - shipments_county_year.parquet  BUYER_STATE, BUYER_COUNTY, year, MME (2006-2019, no FIPS)
  - mortality_county_year.parquet  fips, county_name, state_abbr, year, overdose_deaths,
                                   overdose_reported (2003-2015)

Steps:
  1. Give ARCOS counties a FIPS code by matching against
     the Census county list.
  2. Start from the Census data and left-join
     shipments and mortality onto it by county FIPS and year.
"""

import re
import unicodedata
import pandas as pd


def normalize_county(name):
    """
    Turn a county name into a match key so ARCOS and Census are the same (using regex).
    Examples:
    "SAINT JOHNS" -> "STJOHNS",
    """
    name = (
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().upper()
    )
    name = re.sub(r"\b(COUNTY|PARISH)\b", "", name)
    name = re.sub(r"\b(SAINTE|SAINT|STE)\b", "ST", name)
    return re.sub(r"[^A-Z0-9]", "", name)


def add_state_abbr(census, mortality):
    """Add state abbreviations to Census using the state FIPS -> abbr pairs in mortality."""
    pairs = mortality.assign(st=mortality["county_fips"].str[:2]).drop_duplicates("st")
    abbr = pairs.set_index("st")["state_abbr"]
    return census.assign(state_abbr=census["county_fips"].str[:2].map(abbr))


def add_fips_to_shipments(shipments, census):
    """Match ARCOS county names to Census FIPS and report unmatched records."""
    crosswalk = census.drop_duplicates("county_fips")[
        ["county_fips", "state_abbr", "county_name"]
    ]
    crosswalk = crosswalk.assign(key=crosswalk["county_name"].map(normalize_county))
    shipments = shipments.assign(key=shipments["BUYER_COUNTY"].map(normalize_county))

    # Keep unmatched rows temporarily so we can inspect them.
    matched = shipments.merge(
        crosswalk,
        left_on=["BUYER_STATE", "key"],
        right_on=["state_abbr", "key"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = matched[matched["_merge"] == "left_only"]

    total_mme = matched["MME"].sum()
    unmatched_mme = unmatched["MME"].sum()

    print("\nARCOS FIPS Matching Summary")
    print(f"Unmatched rows: {len(unmatched):,}")
    print(f"Unmatched MME: {unmatched_mme:,.2f}")
    print(
        f"MME successfully matched: " f"{(1 - unmatched_mme / total_mme):.2%}"
        if total_mme > 0
        else "No MME available"
    )

    if not unmatched.empty:
        print("\nUnmatched county names:")
        print(
            unmatched[["BUYER_STATE", "BUYER_COUNTY"]]
            .drop_duplicates()
            .to_string(index=False)
        )

    # Check unmatched shipments in our treatment states.
    for state in ["FL", "WA"]:
        state_unmatched = unmatched[unmatched["BUYER_STATE"] == state]
        print(
            f"{state} unmatched: {len(state_unmatched)} rows, "
            f"{state_unmatched['MME'].sum():,.2f} MME"
        )

    # Preserve the original behavior: drop unmatched counties.
    matched = matched[matched["_merge"] == "both"]

    return matched[["county_fips", "year", "MME"]].rename(columns={"MME": "mme"})


def merge_panel(census, shipments, mortality):
    """Left-join shipments and mortality onto Census county-years (2003-2019)."""
    panel = census[census["year"].between(2003, 2019)]
    panel = panel.merge(
        shipments, on=["county_fips", "year"], how="left", validate="1:1"
    )
    return panel.merge(
        mortality[["county_fips", "year", "overdose_deaths", "overdose_reported"]],
        on=["county_fips", "year"],
        how="left",
        validate="1:1",
    )


def add_outcomes(panel, mortality):
    """Add coverage flags and calculate per-capita outcomes."""
    panel["mortality_in_coverage"] = panel["year"].between(2003, 2015) & panel[
        "county_fips"
    ].isin(mortality["county_fips"])

    panel["overdose_reported"] = panel["overdose_reported"].fillna(False).astype(bool)

    # Identify years covered by the ARCOS shipments dataset.
    panel["shipments_in_coverage"] = panel["year"].between(2006, 2019)

    # Fill missing shipments with zero only within ARCOS coverage years.
    panel.loc[
        panel["shipments_in_coverage"] & panel["mme"].isna(),
        "mme",
    ] = 0

    # Calculate per-capita outcomes.
    panel["mme_per_capita"] = panel["mme"] / panel["population"]
    panel["overdose_deaths_per_100k"] = (
        panel["overdose_deaths"] / panel["population"] * 100_000
    )

    return panel


def main():
    census = pd.read_parquet("census_county_year.parquet")
    shipments = pd.read_parquet("shipments_county_year.parquet")
    mortality = pd.read_parquet("mortality_county_year.parquet")
    mortality = mortality.rename(columns={"fips": "county_fips"})

    # Harmonize Shannon County / Oglala Lakota County FIPS.
    # Census uses 46113 before 2010 and 46102 from 2010 onward.
    # Mortality uses 46113 throughout 2003-2015.
    mortality.loc[
        (mortality["county_fips"] == "46113") & (mortality["year"].between(2010, 2015)),
        "county_fips",
    ] = "46102"

    # Verify that FIPS harmonization does not create duplicate county-years.
    assert not mortality.duplicated(
        ["county_fips", "year"]
    ).any(), "Duplicate mortality county-years after FIPS harmonization"

    census = add_state_abbr(census, mortality)
    shipments = add_fips_to_shipments(shipments, census)
    panel = add_outcomes(merge_panel(census, shipments, mortality), mortality)

    assert panel["state_abbr"].notna().all()
    assert not panel.duplicated(["county_fips", "year"]).any()

    panel.to_parquet("merged_county_year.parquet", index=False)
    print(f"Done: merged_county_year.parquet {panel.shape}")


if __name__ == "__main__":
    main()
