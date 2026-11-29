"""This file contains functions and variables which are likely to be used within multiple scripts.
Functions created using Gemini Hydrogen 4.0 include a comment of the form: # Used Gemini Hydrogen 4.0 to develop this logic."""

import numpy as np
import pandas as pd
from datetime import datetime
from statsmodels.tsa.x13 import x13_arima_select_order, x13_arima_analysis, X13Error
from pathlib import Path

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
    # Used Gemini Hydrogen 4.0 to develop this logic.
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
                             x13_folder: str | Path,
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