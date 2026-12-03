"""Gemini Hydrogen 4.0 was used to generate the parsing logic for this file to get a dataframe in a long format."""

import re
import pandas as pd
from pathlib import Path
from utility import convert_daily_monthly_to_quarterly

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def parse_nahb_national(nahb_national_path: Path | str) -> pd.DataFrame:
    """Parse NAHB/Wells Fargo HMI Components History (.xls) into a long DataFrame."""
    xls = pd.ExcelFile(nahb_national_path)
    raw = pd.read_excel(xls, sheet_name=0, header=None)

    records = []
    current_component = None
    years = None

    for _, row in raw.iterrows():
        col0 = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        # Normalize internal whitespace (e.g., "Single-Family:  Present" -> "Single-Family: Present")
        col0_clean = re.sub(r"\s+", " ", col0)
        rest = row.iloc[1:]

        # Skip title and subtitle rows
        if col0_clean.startswith("Table ") or col0_clean.startswith("("):
            continue

        # Component section header: label in col 0, all other columns empty
        if col0_clean and rest.isna().all():
            current_component = col0_clean
            years = None
            continue

        # Year header row: col 0 is empty, remaining columns hold calendar years
        if not col0_clean and rest.notna().any():
            years = [int(y) if pd.notna(y) else None for y in rest]
            continue

        # Monthly data row
        month_key = col0_clean.rstrip(".")
        if month_key in MONTH_MAP and current_component and years is not None:
            month_num = MONTH_MAP[month_key]
            for year, val in zip(years, rest):
                if year is not None and pd.notna(val):
                    records.append({
                        "component": current_component,
                        "date": pd.Timestamp(year=year, month=month_num, day=1),
                        "year": year,
                        "month": month_num,
                        "month_name": month_key,
                        "value": val,
                    })

    df = pd.DataFrame(records)
    df["value"] = pd.to_numeric(df["value"])
    df.sort_values(["component", "date"], ignore_index=True)

    df.drop(columns = ["year", "month", "month_name"], inplace=True)

    df = convert_daily_monthly_to_quarterly(
        df = df,
        aggregation_function = "mean",
        date_column_name = "date",
        group_columns = [
            "component"
        ]
    )

    return df