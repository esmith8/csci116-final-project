"""This script was generated using Gemini Hydrogen 4.0 to parse the BEA Regional Price Parities file."""

import pandas as pd
from pathlib import Path
from utility import convert_annual_to_quarterly

def parse_regional_price_parities(regional_price_parities_by_msa_path: Path | str):
    # Read CSV while preserving leading zeros in GeoFIPS and converting '(NA)' to NaN
    df = pd.read_csv(
        regional_price_parities_by_msa_path,
        dtype={"GeoFIPS": str},
        na_values=["(NA)"],
        skipinitialspace=True,
    )

    # Remove the trailing BEA footnote rows at the bottom of the file
    df = df.dropna(subset=["LineCode"]).copy()

    # Strip extra leading/trailing whitespace from text columns
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

    # Cast LineCode to nullable integer
    df["LineCode"] = df["LineCode"].astype("Int64")

    # Dynamically separate metadata columns from 4-digit year columns
    year_cols = [col for col in df.columns if col.isdigit()]
    id_cols = [col for col in df.columns if col not in year_cols]

    # Reshape from wide to long format
    df_long = df.melt(
        id_vars=id_cols,
        value_vars=year_cols,
        var_name="Year",
        value_name="Value",
    )

    # Convert year strings (e.g., "2008") to datetime64[ns] (defaults to Jan 1 of each year)
    df_long["Year"] = pd.to_datetime(df_long["Year"], format="%Y")
    df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

    # [EVAN] Gemini Hydrogen 4.0 has succeeded in parsing the file into a long format dataframe
    # However, additional processing is still required. The first step is to drop all unnecessary columns.

    COLUMNS_TO_DROP = [
        "GeoName",
        "Region",
        "TableName",
        "LineCode",
        "IndustryClassification"
    ]

    COLUMN_RENAME_DICT = {
        "GeoFIPS": "msa_code",
        "Description": "description",
        "Unit": "unit",
        "Value": "value",
        "Year": "date"
    }

    COLUMNS_TO_GROUP_BY = [
        "msa_code",
        "description",
        "unit"
    ]

    df_long.drop(columns=COLUMNS_TO_DROP, inplace = True)
    df_long.rename(columns=COLUMN_RENAME_DICT, inplace = True)

    # Rows with an NA value must be dropped
    df_long = df_long[~df_long["value"].isna()]
    
    quarterly_rpp_df = convert_annual_to_quarterly(
        df = df_long,
        method = "interpolate",
        date_col = "date",
        group_cols = COLUMNS_TO_GROUP_BY
    )

    return quarterly_rpp_df