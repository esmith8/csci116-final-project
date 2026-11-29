"""This file contains functions and variables which are likely to be used within multiple scripts.
Functions created using Gemini Hydrogen 4.0 include a comment of the form: # Used Gemini Hydrogen 4.0 to develop this logic."""

import numpy as np
import pandas as pd

from statsmodels.tsa.x13 import x13_arima_select_order, x13_arima_analysis

import tomllib
from pathlib import Path

CONFIG_FILENAME = "config_template.toml"
config_path = Path(CONFIG_FILENAME)
config = tomllib.loads(config_path.read_text(encoding="utf-8"))

X13_FOLDER = config["X13"]["x13_folder"]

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

def seasonally_adjust_series(series: pd.Series) -> pd.Series:
    """The purpose of this function is to seasonally adjust a series using the default X13 parameters."""

    result = x13_arima_analysis(
        endog = series,
        x12path = X13_FOLDER # It is necessary to install the x13as binary and update its location in config.toml
    )

    # Returning the new seasonally adjusted series.
    return result.seasonal_adjusted