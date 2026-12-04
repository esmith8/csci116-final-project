"""This script was generated using Gemini Hydrogen 4.0 to parse the BEA Implicit Regional Price Deflator file."""

import pandas as pd
from pathlib import Path
from utility import convert_annual_to_quarterly

def parse_implicit_regional_price_deflator(implicit_regional_price_deflator_path: Path | str) -> pd.DataFrame:
    """
    Reads a BEA MAIRPD CSV file, removes trailing footnote rows,
    reshapes annual columns into long format, and converts years to datetime.
    """
    df = pd.read_csv(implicit_regional_price_deflator_path)

    # Remove the trailing BEA footnote rows where GeoName is missing
    df = df.dropna(subset=["GeoName"]).copy()

    # Strip extra whitespace and literal quotes from string identifier columns
    df["GeoFIPS"] = df["GeoFIPS"].astype(str).str.strip(' "')
    for col in ["GeoName", "TableName", "Description", "Unit"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Separate identifier columns from 4-digit year columns (2008-2024)
    year_cols = [col for col in df.columns if col.isdigit()]
    id_cols = [col for col in df.columns if col not in year_cols]

    # Reshape from wide to long format
    long_df = df.melt(
        id_vars=id_cols,
        value_vars=year_cols,
        var_name="Year",
        value_name="Value",
    )

    # Convert year strings to datetime (defaults to Jan 1 of each year)
    long_df["Year"] = pd.to_datetime(long_df["Year"], format="%Y")

    # Convert deflator values to float, coercing BEA "(NA)" strings to NaN
    long_df["Value"] = pd.to_numeric(long_df["Value"], errors="coerce")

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

    long_df.drop(columns=COLUMNS_TO_DROP, inplace = True)
    long_df.rename(columns=COLUMN_RENAME_DICT, inplace = True)
    
    quarterly_irpd_df = convert_annual_to_quarterly(
        df = long_df,
        method = "interpolate",
        date_col = "date",
        group_cols = COLUMNS_TO_GROUP_BY
    )

    return quarterly_irpd_df