"""This script was generated using Gemini Hydrogen 4.0 to parse the state taxes file."""

import io
from pathlib import Path
import re
import zipfile
import pandas as pd

from utility import convert_annual_to_quarterly

TARGET_SHEETS = [
    "PIT_history",
    "PIT_history_supplement",
    "CIT_history",
    "CIT_history_supplement",
    "GST_history",
]


def _read_excel_ignore_styles(
    state_tax_path: str | Path,
    sheets: list[str],
) -> dict[str, pd.DataFrame]:
  """Read an .xlsx workbook while bypassing malformed stylesheet XML."""
  try:
    return pd.read_excel(
        state_tax_path, sheet_name=sheets, engine="calamine"
    )
  except ImportError:
    # Fallback using standard library: remove broken xl/styles.xml and cell style IDs in memory
    clean_buffer = io.BytesIO()
    with (
        zipfile.ZipFile(state_tax_path, "r") as zin,
        zipfile.ZipFile(clean_buffer, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
      for item in zin.infolist():
        fname = item.filename
        if fname.lower() == "xl/styles.xml":
          continue
        data = zin.read(fname)
        if fname.lower().startswith(
            "xl/worksheets/"
        ) and fname.lower().endswith(".xml"):
          data = re.sub(rb'\s+s="\d+"', b"", data)
        zout.writestr(item, data)

    clean_buffer.seek(0)
    return pd.read_excel(clean_buffer, sheet_name=sheets, engine="openpyxl")


def parse_state_taxes(
    state_tax_path: str | Path,
    sheets: list[str] = TARGET_SHEETS,
) -> pd.DataFrame:
  """Parse wide historical state tax Excel sheets into long-format DataFrames

  with a pandas datetime `date` column.
  """
  raw_sheets = _read_excel_ignore_styles(state_tax_path, sheets=sheets)
  parsed_dfs: dict[str, pd.DataFrame] = {}
  list_of_rate_dataframes = [] # [EVAN] This is better than returning a dictionary of separate dataframes
  for sheet_name, df in raw_sheets.items():
    df = df.copy()

    # Promote the row containing "State" if title/note rows appear above the header row
    if not any(str(col).strip().lower() == "state" for col in df.columns):
      header_matches = df.index[
          df.apply(
              lambda r: r.astype(str).str.strip().str.lower().eq("state").any(),
              axis=1,
          )
      ]
      if len(header_matches) > 0:
        header_idx = header_matches[0]
        df.columns = df.iloc[header_idx].astype(str).str.strip()
        df = df.iloc[header_idx + 1 :].reset_index(drop=True)

    df.columns = [str(col).strip() for col in df.columns]

    # Identify 4-digit year columns vs. state identifier columns
    year_cols = [col for col in df.columns if re.fullmatch(r"\d{4}", col)]
    id_cols = [
        col
        for col in df.columns
        if col not in year_cols and not col.startswith("Unnamed")
    ]

    # Drop blank rows or trailing footnote rows where the primary identifier is missing
    if id_cols:
      df = df.dropna(subset=[id_cols[0]]).reset_index(drop=True)

    # Reshape wide -> long
    long_df = df.melt(
        id_vars=id_cols,
        value_vars=year_cols,
        var_name="year",
        value_name="rate",
    )

    # Convert year strings to pandas datetime objects and coerce rates to numeric
    long_df["date"] = pd.to_datetime(long_df["year"], format="%Y")
    long_df["rate"] = (pd.to_numeric(long_df["rate"], errors="coerce") * 100).round(2) # Rates are in decimal form, multiplying by 100 to make it something like 2.8% instead of 0.028

    ordered_cols = [*id_cols, "date", "rate"]
    # [EVAN] The original output got close, but included unnecessary rows.
    # Removing rows with NA rate values.
    long_df = long_df[~long_df["rate"].isna()]

    # [EVAN] Similarly, additional rows/values need to be removed. These will be removed
    # based on matching values in the first colum of the new long_df.
    long_df = long_df[ordered_cols]

    VALUES_TO_AVOID = [
      "Top Federal PIT Rate",
      "# of states with tax",
      "Median, all states",
      "Median, states w/ tax",
      "Mean, all states",
      "Mean, states w/ tax",
      "Top Federal CIT Rate"
    ]

    # Filtering logic created using Gemini Hydrogen 4.0 since the name of the first column can change
    long_df = long_df[
        ~long_df.iloc[:, 0].astype(str).str.strip().isin(VALUES_TO_AVOID)
    ].reset_index(drop=True)

    # [EVAN] Subsetting long_df to only contain values from a date range relevant to the analysis (data from 1900 through 1989 likely won't be used in any meaningful capacity)
    # This is purely to reduce the amount of rows saved in the already rather large database.
    long_df = long_df[long_df["date"] >= "1990-01-01"]

    # It is necessary to convert the frequency from annual to quarterly.
    # For this instance, I have chosen to use the "repeat" interpolation method
    # because the state tax rate is effective for the entirety of the calendar year.
    first_column_name = long_df.columns[0]
    long_df = convert_annual_to_quarterly(
      df = long_df,
      method = "repeat",
      date_col = "date",
      group_cols = [
        first_column_name # Only the first column is needed to group by
      ]
    )

    parsed_dfs[sheet_name] = long_df

    # [EVAN] Making a standardized column name indicating the rate type so all the dataframes can be concatenated
    long_df["rate_type"] = first_column_name
    long_df.rename(columns={first_column_name: "state_full"}, inplace = True)
    list_of_rate_dataframes.append(long_df)

  return pd.concat(list_of_rate_dataframes, ignore_index = True)