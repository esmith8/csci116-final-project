"""This script was generated using Gemini Hydrogen 4.0 to parse the BEA State Quarterly GDP file."""

import pandas as pd
from pathlib import Path

from utility import seasonally_adjust_dataframes

def parse_state_quarterly_gdp(state_quarterly_gdp_path: Path | str,
                              x13_folder: Path | str) -> pd.DataFrame:
    """
    Parse a BEA State Quarterly GDP CSV file from wide format into long format
    and convert 'YYYY:QN' quarter headers into pandas datetime timestamps.
    """
    df = pd.read_csv(state_quarterly_gdp_path)

    # Remove the trailing BEA footnote/source rows where LineCode is NaN
    df = df.dropna(subset=["LineCode"]).copy()

    # Clean identifier columns (GeoFIPS contains leading spaces and literal quotes)
    df["GeoFIPS"] = df["GeoFIPS"].astype(str).str.strip().str.strip('"')
    df["GeoName"] = df["GeoName"].astype(str).str.strip()
    df["LineCode"] = df["LineCode"].astype(int)

    # Separate metadata columns from quarterly columns ('2005:Q1' ... '2026:Q2')
    quarter_cols = [col for col in df.columns if ":Q" in col]
    id_cols = [col for col in df.columns if col not in quarter_cols]

    # Reshape wide quarterly columns into long format
    long_df = df.melt(
        id_vars=id_cols,
        value_vars=quarter_cols,
        var_name="Quarter",
        value_name="Value",
    )

    # Convert 'YYYY:QN' strings to quarter-start datetimes without dateutil warnings
    parts = long_df["Quarter"].str.extract(r"^(?P<year>\d{4}):Q(?P<q>[1-4])$")
    long_df["Date"] = pd.to_datetime(
        {
            "year": parts["year"].astype(int),
            "month": (parts["q"].astype(int) - 1) * 3 + 1,
            "day": 1,
        }
    )

    # Coerce any BEA suppression flags (e.g., '(D)', '(NA)') to NaN
    long_df["Value"] = pd.to_numeric(long_df["Value"], errors="coerce")

    # [EVAN] Gemini Hydrogen 4.0 has succeeded in parsing the file into a long format dataframe
    # However, additional processing is still required. The first step is to drop all unnecessary columns.
    COLUMNS_TO_DROP = [
        "GeoFIPS",
        "Region",
        "TableName",
        "LineCode",
        "IndustryClassification",
        "Quarter"
    ]

    COLUMN_RENAME_DICT = {
        "GeoName": "state_full",
        "Description": "description",
        "Unit": "unit",
        "Value": "value",
        "Date": "date"
    }

    COLUMNS_TO_GROUP_BY = [
        "state_full",
        "description",
        "unit"
    ]

    long_df.drop(columns=COLUMNS_TO_DROP, inplace = True)
    long_df.rename(columns=COLUMN_RENAME_DICT, inplace = True)
    list_of_state_gdp_dataframes = [group for _, group in long_df.groupby(COLUMNS_TO_GROUP_BY, sort = False)]
    # It is also necessary to seasonally adjust the values.
    seasonally_adjusted_df_list = seasonally_adjust_dataframes(
        list_of_dataframes = list_of_state_gdp_dataframes,
        columns_to_seasonally_adjust = ["value"],
        x13_folder = x13_folder,
        date_col = "date"
    )

    seasonally_adjusted_df = pd.concat(seasonally_adjusted_df_list, ignore_index = True)

    return seasonally_adjusted_df