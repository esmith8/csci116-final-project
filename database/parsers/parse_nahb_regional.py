"""Gemini Hydrogen 4.0 was used to generate the parsing logic for this file to get a dataframe in a long format."""

import calendar
import pandas as pd
from pathlib import Path
from utility import convert_daily_monthly_to_quarterly

MONTH_MAP = {m: i for i, m in enumerate(calendar.month_abbr) if m}


def parse_nahb_regional(nahb_regional_path: Path | str) -> pd.DataFrame:
    """Parse NAHB/Wells Fargo Regional HMI historical .xls file into a long DataFrame."""
    # Note: pandas requires `xlrd` (`pip install xlrd`) to read legacy .xls files
    xls = pd.ExcelFile(nahb_regional_path)
    raw = pd.read_excel(xls, sheet_name=0, header=None)

    records = []
    current_years = {}
    current_months = {}
    current_statuses = {}

    for _, row in raw.iterrows():
        first_cell = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        data_cells = row.iloc[1:]

        # Skip blank separator rows
        if not first_cell and data_cells.isna().all():
            continue

        if not first_cell:
            non_null = data_cells.dropna()

            # 1. Year header row (forward-fills across columns, handling 2004 in col 1 & 2005 in cols 2..13)
            if not non_null.empty and all(
                str(v).strip().isdigit() and len(str(v).strip()) == 4
                for v in non_null
            ):
                year_series = pd.to_numeric(data_cells, errors="coerce").ffill()
                current_years = {
                    col: int(val) for col, val in year_series.items() if pd.notna(val)
                }
                current_months = {}
                current_statuses = {}
                continue

            # 2. Month header row (Dec, Jan, Feb, ..., Dec)
            if not non_null.empty and all(
                str(v).strip()[:3].title() in MONTH_MAP for v in non_null
            ):
                current_months = {
                    col: str(val).strip()[:3].title()
                    for col, val in data_cells.items()
                    if pd.notna(val)
                }
                current_statuses = {}
                continue

            # 3. Optional status annotation row (e.g., 'Revised', 'Prelim')
            if not non_null.empty and current_months:
                current_statuses = {
                    col: str(val).strip()
                    for col, val in data_cells.items()
                    if pd.notna(val)
                }
                continue

        # 4. Region data rows (Northeast, Midwest, South, West)
        if first_cell and current_years and current_months:
            for col, month_abbr in current_months.items():
                num_val = pd.to_numeric(row.iloc[col], errors="coerce")
                year = current_years.get(col)
                if pd.notna(num_val) and year is not None:
                    month_num = MONTH_MAP[month_abbr]
                    records.append(
                        {
                            "date": pd.Timestamp(year=year, month=month_num, day=1),
                            "year": year,
                            "month": month_num,
                            "month_name": month_abbr,
                            "region": first_cell,
                            "hmi": int(round(num_val)) if float(num_val).is_integer() else float(num_val),
                            "status": current_statuses.get(col, "Final"),
                        }
                    )

    regional_df = (
        pd.DataFrame(records)
        .sort_values(["date", "region"])
        .reset_index(drop=True)
    )

    regional_df.drop(columns=["year", "month", "month_name", "status"], inplace=True)

    regional_df = convert_daily_monthly_to_quarterly(
        df = regional_df,
        aggregation_function = "mean",
        date_column_name = "date",
        group_columns = ["region"]
    )

    return regional_df