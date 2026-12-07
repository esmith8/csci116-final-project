"""This script was generated using Gemini Hydrogen 4.0 to parse the BEA State PCE file."""

import pandas as pd
from pathlib import Path
from utility import convert_annual_to_quarterly

def parse_state_personal_consumption_expenditures(state_personal_consumption_expenditures_path: str) -> pd.DataFrame:
    """
    Parse the BEA State Personal Consumption Expenditures (SAPCE1) CSV from wide
    to long format and convert annual year columns to pandas datetime objects.
    """
    df = pd.read_csv(state_personal_consumption_expenditures_path)

    # Drop the 4 trailing BEA footnote/metadata rows at the bottom of the CSV
    df = df.dropna(subset=["TableName"]).copy()

    # Strip leading/trailing whitespace and literal quotes around GeoFIPS codes
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    df["GeoFIPS"] = df["GeoFIPS"].str.strip('"')
    df["LineCode"] = df["LineCode"].astype(int)

    # Separate identifier columns from 4-digit year columns (1997–2025)
    year_cols = [col for col in df.columns if col.isdigit()]
    id_cols = [col for col in df.columns if col not in year_cols]

    # Reshape from wide to long format
    df_long = df.melt(
        id_vars=id_cols,
        value_vars=year_cols,
        var_name="Year",
        value_name="Value",
    )

    # Convert Year strings to datetime (e.g., "1997" -> 1997-01-01) and Value to float
    df_long["Year"] = pd.to_datetime(df_long["Year"], format="%Y")
    df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

    # [EVAN] Gemini Hydrogen 4.0 has succeeded in parsing the file into a long format dataframe
    # However, additional processing is still required. The first step is to drop all unnecessary columns.

    COLUMNS_TO_DROP = [
        "GeoFIPS",
        "Region",
        "TableName",
        "LineCode",
        "IndustryClassification"
    ]

    COLUMN_RENAME_DICT = {
        "GeoName": "state_full",
        "Description": "description",
        "Unit": "unit",
        "Value": "value",
        "Year": "date"
    }

    COLUMNS_TO_GROUP_BY = [
        "state_full",
        "description",
        "unit"
    ]

    df_long.drop(columns=COLUMNS_TO_DROP, inplace = True)
    df_long.rename(columns=COLUMN_RENAME_DICT, inplace = True)

    # Rows with an NA value must be dropped
    df_long = df_long[~df_long["value"].isna()]
    
    quarterly_pce_df = convert_annual_to_quarterly(
        df = df_long,
        method = "interpolate",
        date_col = "date",
        group_cols = COLUMNS_TO_GROUP_BY
    )

    return quarterly_pce_df