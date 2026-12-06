"""This file contains functions and variables which are likely to be used within multiple scripts.
Functions created using Gemini Hydrogen 4.0 include a comment of the form: # Used Gemini Hydrogen 4.0 to develop this logic."""

import os
import numpy as np
import pandas as pd
from datetime import datetime
from statsmodels.tsa.x13 import x13_arima_select_order, x13_arima_analysis, X13Error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def connect_qcew_crosswalk_with_metro_mappings(qcew_crosswalk_path: str | Path,
                                               metro_mappings_path: str | Path) -> tuple[list, dict]:
    """This function provides the following two variables:
    
    msa_codes_of_interest - A list containing all MSA codes of interest
    
    county_to_msa_dict - A dictionary mapping all county codes to MSA codes"""
    # metro_mappings columns
    QCEW_MSA_CODE = "qcew_msa_code"

    # qcew_crosswalk columns
    COUNTY_CODE_COLUMN = "County Code"
    MSA_CODE_COLUMN = "MSA Code"
    
    # Industry codes will be linked with metros later (after all dataframes are stored in the database),
    # the important factor here is to get a list of all the unique QCEW MSA Codes.
    # This way, only data pertaining to these MSA codes will be saved in the final dataframe, 
    # greatly reducing the overall number of rows contained in the final dataframe.
    metro_mappings = pd.read_csv(metro_mappings_path)
    msa_codes_of_interest = metro_mappings[QCEW_MSA_CODE].unique().tolist()

    # The correct mappings for 2024 and onward are contained in the third sheet
    # Implemented Gemini Hydrogen 4.0's suggestion to use dtype str to ensure that the values aren't read in as numbers accidentally.
    qcew_crosswalk = pd.read_excel(qcew_crosswalk_path, 
                                   sheet_name = 2,
                                   dtype = {COUNTY_CODE_COLUMN: str,
                                            MSA_CODE_COLUMN: str})

    # Subsetting crosswalk dataframe to only contain rows which contain MSA values of interest.
    qcew_crosswalk = qcew_crosswalk[qcew_crosswalk[MSA_CODE_COLUMN].isin(msa_codes_of_interest)]

    # Using the unique county to msa combinations, the county to msa dictionary can be populated.
    county_to_msa_dict = {}
    for _, row in qcew_crosswalk.iterrows():
        county = row[COUNTY_CODE_COLUMN]
        msa = row[MSA_CODE_COLUMN]
        county_to_msa_dict[county] = msa

    return msa_codes_of_interest, county_to_msa_dict

def convert_daily_monthly_to_quarterly(df: pd.DataFrame, 
                                       aggregation_function: str = "mean",
                                       date_column_name: str = "date",
                                       group_columns: list[str] | None = None) -> pd.DataFrame:
    """The purpose of this function is to convert a dataframe with daily or monthly
    data to a quarterly frequency.

    aggregation_function - "mean" by default, "sum" when specified

    date_column_name - "date" by default

    group_columns - A list of column names which should be used for grouping aggregated rows. For example,
    group_columns = [
        CITY_COLUMN,
        STATE_COLUMN
    ]
    Do not include the date_column_name in the group_columns parameter."""
    # Used Gemini Hydrogen 4.0 to develop this logic.
    if aggregation_function not in ("mean", "sum"):
        raise ValueError("aggregation_function must be either 'mean' or 'sum'")

    df = df.copy()
    df[date_column_name] = pd.to_datetime(df[date_column_name]).dt.to_period("Q").dt.to_timestamp()

    by_cols = (group_columns or []) + [date_column_name]
    grouped = df.groupby(by_cols, as_index=False)

    if aggregation_function == "mean":
        return grouped.mean(numeric_only=True)
    return grouped.sum(numeric_only=True)

# Used Gemini Hydrogen 4.0 to develop this logic.
def convert_annual_to_quarterly(
    df: pd.DataFrame,
    method: str = "repeat",
    date_col: str = "date",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Expands each annual row into 4 quarterly rows (Jan 1, Apr 1, Jul 1, Oct 1).
    
    method - "repeat" by default, "divide" or "interpolate" when specified

    date_column_name - "date" by default

    group_columns - A list of column names which should be used for grouping interpolated rows. For example,
    group_columns = [
        CITY_COLUMN,
        STATE_COLUMN
    ]
    Do not include the date_column_name in the group_columns parameter."""

    if method not in ("repeat", "divide", "interpolate"):
        raise ValueError("method must be 'repeat', 'divide', or 'interpolate'")

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    sort_cols = (group_cols or []) + [date_col]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    df_q = df.loc[df.index.repeat(4)].reset_index(drop=True)
    years = df[date_col].dt.year.repeat(4).reset_index(drop=True)
    months = [1, 4, 7, 10] * len(df)
    df_q[date_col] = pd.to_datetime({"year": years, "month": months, "day": 1})

    exclude = set(sort_cols)
    num_cols = [
        c for c in df_q.select_dtypes(include="number").columns if c not in exclude
    ]

    if method == "divide":
        df_q[num_cols] = df_q[num_cols] / 4
    elif method == "interpolate":
        # Anchor the annual value on Q1 and clear Q2-Q4 so pandas interpolates between years
        df_q.loc[df_q.index % 4 != 0, num_cols] = np.nan

        if group_cols:
            df_q[num_cols] = df_q.groupby(group_cols)[num_cols].transform(
                lambda s: s.interpolate(method="linear")
            )
        else:
            df_q[num_cols] = df_q[num_cols].interpolate(method="linear")

    return df_q

# Used Gemini Hydrogen 4.0 to develop this function based on convert_annual_to_quarterly.
def convert_semiannual_to_quarterly(
    df: pd.DataFrame,
    method: str = "repeat",
    date_col: str = "date",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Expands each semiannual row into 2 quarterly rows (Jan 1 & Apr 1 for H1, Jul 1 & Oct 1 for H2).
    
    method - "repeat" by default, "divide" or "interpolate" when specified

    date_column_name - "date" by default

    group_columns - A list of column names which should be used for grouping interpolated rows. For example,
    group_columns = [
        CITY_COLUMN,
        STATE_COLUMN
    ]
    Do not include the date_column_name in the group_columns parameter."""
    if method not in ("repeat", "divide", "interpolate"):
        raise ValueError("method must be 'repeat', 'divide', or 'interpolate'")

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    sort_cols = (group_cols or []) + [date_col]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    df_q = df.loc[df.index.repeat(2)].reset_index(drop=True)
    years = df[date_col].dt.year.repeat(2).reset_index(drop=True)

    # Map H1 (months 1–6) -> [1, 4] and H2 (months 7–12) -> [7, 10]
    base_months = np.where(df[date_col].dt.month >= 7, 7, 1).repeat(2)
    months = base_months + np.tile([0, 3], len(df))
    df_q[date_col] = pd.to_datetime({"year": years, "month": months, "day": 1})

    exclude = set(sort_cols)
    num_cols = [
        c for c in df_q.select_dtypes(include="number").columns if c not in exclude
    ]

    if method == "divide":
        df_q[num_cols] = df_q[num_cols] / 2
    elif method == "interpolate":
        # Anchor the semiannual value on Q1/Q3 and clear Q2/Q4 so pandas interpolates between periods
        df_q.loc[df_q.index % 2 != 0, num_cols] = np.nan

        if group_cols:
            df_q[num_cols] = df_q.groupby(group_cols)[num_cols].transform(
                lambda s: s.interpolate(method="linear")
            )
        else:
            df_q[num_cols] = df_q[num_cols].interpolate(method="linear")

    return df_q

# Used Gemini Hydrogen 4.0 to develop this function to convert a dataframe to a series for seasonal adjustment purposes.
def to_time_series(
    df: pd.DataFrame,
    value_col: str,
    date_col: str = "date"
) -> pd.Series:
    """Convert a DataFrame's value and date columns into a time-indexed Series.
    
    Assumes that the series is already sorted in chronological order."""
    if value_col not in df.columns or date_col not in df.columns:
        raise KeyError(f"Columns '{value_col}' and/or '{date_col}' not found in DataFrame.")

    date_index = df[date_col]
    series = pd.Series(
        data=df[value_col].to_numpy(),
        index=date_index,
        name=value_col,
    )
    series.index.name = date_col

    return series

def seasonally_adjust_series(df: pd.DataFrame,
                             columns_to_seasonally_adjust: list[str],
                             x13_folder: str,
                             date_col: str = "date",
                             sa_extension: str = "_sa") -> pd.DataFrame:
                            #  start: str | datetime | None = None,
                            #  freq: str | None = None) -> pd.Series:
    """The purpose of this function is to seasonally adjust one or more series using the default X13 parameters.

    If your series does not have a dates index then start and freq are not optional.

    start : str, datetime
    Must be given if endog does not have date information in its index. Anything accepted by pandas.DatetimeIndex for the start value.

    freq : str
    Must be given if endog does not have date information in its index. Anything accepted by pandas.DatetimeIndex for the freq value.
    """
    for column in columns_to_seasonally_adjust:
        series = to_time_series(df = df,
                                value_col = column,
                                date_col = date_col)
        # Ran into issues with attempting seasonal adjustment on series with 0, according to Gemini Hydrogen 4.0 the fix for that is
        # to set log to False for these series if there is a value of 0.
        log = None # default log value
        if 0 in series.values:
            log = False
        try:
            result = x13_arima_analysis(
                endog = series,
                x12path = x13_folder, # It is necessary to install the x13as binary and update its location in config.toml
                log = log
            )

            df[column + sa_extension] = df[date_col].map(result.seasadj)
        except (FileNotFoundError, X13Error) as e:
            # X-13 found no seasonal pattern to adjust or could not fit the series;
            # For our purposes, it is best to leave this column with NA values to indicate that the original series is sufficiently free of seasonality.
            df[column + sa_extension] = None

    # Returning the new seasonally adjusted series.
    return df

def _resolve_x13_path(x13_folder: str | Path | None) -> str:
    # Previously, this function was not necessary but because of the line "list_of_seasonally_adjusted_dataframes = [f.result() for f in futures]"
    # in the seasonally_adjust_dataframes function, it was necessary to expand the x13_folder to a hardcoded path, not just a relative one.
    # Code below generated using Gemini Hydrogen 4.0
    if not x13_folder:
        raise ValueError(f"x13_folder is empty or None (got {x13_folder!r}). Check config_template.toml.")

    resolved = Path(x13_folder).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"x13_folder does not exist: {resolved} (raw value: {x13_folder!r}, cwd: {os.getcwd()})"
        )

    if resolved.is_dir():
        # I had to add "x13as_ascii.exe" to the list of candidates, as that is the version of x13 that I am using.
        candidates = ("x13as_ascii.exe", "x13as.exe", "x12a.exe", "x13as", "x12a")
        if not any((resolved / name).exists() for name in candidates):
            files = [p.name for p in resolved.iterdir()]
            raise FileNotFoundError(
                f"No x13as/x12a executable in {resolved}. Found: {files}"
            )

    return str(resolved)

def improved_seasonally_adjust_series(
    group: pd.DataFrame,
    columns_to_seasonally_adjust: list[str],
    x13_folder: str,
    date_col: str,
    sa_extension: str = "_sa"
) -> pd.DataFrame:
    # Set index once per group so every column is already a time-indexed Series
    indexed_group = group.set_index(date_col)

    for col in columns_to_seasonally_adjust:
        series = indexed_group[col]
        log = False if (series.to_numpy() == 0).any() else None

        try:
            result = x13_arima_analysis(
                endog=series,
                x12path=x13_folder,
                log=log,
            )
            indexed_group[col + sa_extension] = result.seasadj
        except X13Error:
            # Use np.nan to preserve float64 dtype instead of object dtype
            indexed_group[col + sa_extension] = np.nan

    return indexed_group.reset_index()

def seasonally_adjust_dataframes(
    list_of_dataframes: list[pd.DataFrame],
    columns_to_seasonally_adjust: list[str],
    x13_folder: str,
    date_col: str,
    sa_extension: str = "_sa",
    max_workers: int | None = None,
) -> list[pd.DataFrame]:
    # Used Gemini Hydrogen 4.0 to implement parallelization to improve seasonal adjustment runtime
    # because the original method was taking forever.
    x13_folder = _resolve_x13_path(x13_folder)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                improved_seasonally_adjust_series,
                current_dataframe,
                columns_to_seasonally_adjust,
                x13_folder,
                date_col,
                sa_extension
            )
            for current_dataframe in list_of_dataframes
        ]

        list_of_seasonally_adjusted_dataframes = [f.result() for f in futures]

    return list_of_seasonally_adjusted_dataframes