"""This script was generated mostly using Gemini Hydrogen 4.0. The purpose of this script is to parse the Zillow Home Value Index data into a long format, convert the frequency from monthly to quarterly, and seasonally adjust where necessary."""

import pandas as pd
from pathlib import Path
from utility import seasonally_adjust_dataframes, seasonally_adjust_series

# It was necessary to use Gemini Hydrogen 4.0 to revamp the convert the monthly to quarterly function to include NA rows for quarters which have no data.
# This is because the original function resulted in issues where the row for quarter 2009-01-01 did not exist at all because there were no associated values.
def convert_daily_monthly_to_quarterly(df: pd.DataFrame, 
                                       aggregation_function: str = "mean",
                                       date_column_name: str = "date",
                                       group_columns: list[str] | None = None) -> pd.DataFrame:
    """The purpose of this function is to convert a dataframe with daily or monthly
    data to a quarterly frequency, inserting NaN rows for missing quarters.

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

    group_cols = group_columns or []
    by_cols = group_cols + [date_column_name]
    grouped = df.groupby(by_cols, as_index=False)

    if aggregation_function == "mean":
        result = grouped.mean(numeric_only=True)
    else:
        result = grouped.sum(numeric_only=True)

    if result.empty:
        return result

    if not group_cols:
        full_idx = pd.date_range(
            start=result[date_column_name].min(),
            end=result[date_column_name].max(),
            freq="QS",
            name=date_column_name,
        )
        return result.set_index(date_column_name).reindex(full_idx).reset_index()

    reindexed_groups = []
    for keys, group in result.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        full_idx = pd.date_range(
            start=group[date_column_name].min(),
            end=group[date_column_name].max(),
            freq="QS",
            name=date_column_name,
        )
        reindexed = (
            group.drop(columns=group_cols)
            .set_index(date_column_name)
            .reindex(full_idx)
            .reset_index()
        )
        for col, val in zip(group_cols, keys):
            reindexed[col] = val
        reindexed_groups.append(reindexed)

    col_order = group_cols + [date_column_name] + [
        c for c in result.columns if c not in group_cols and c != date_column_name
    ]
    return pd.concat(reindexed_groups, ignore_index=True)[col_order]

REGION_ID = "region_id"
REGION_NAME = "region_name",
STATE = "state"
DATE = "date"
PRICE = "price"
TYPE = "type"
INTERPOLATED_COLUMN = "interpolated"

def parse_zhvi_file(filepath: str,
                    region_id_list: list[str],
                    dropna: bool = True) -> pd.DataFrame:
    """Parse wide-format rental price CSV data into a long-format DataFrame."""
    df = pd.read_csv(filepath, dtype = {"RegionID": str})

    id_cols = ["RegionID", "SizeRank", "RegionName", "RegionType", "StateName"]

    long_df = df.melt(
        id_vars=id_cols,
        var_name=DATE,
        value_name=PRICE,
    )

    long_df[DATE] = pd.to_datetime(long_df[DATE], format="%Y-%m-%d")
    long_df[PRICE] = pd.to_numeric(long_df[PRICE], errors="coerce")

    # It's best to remove NA values since they won't be used for training/testing/prediction.
    if dropna:
        long_df = long_df.dropna(subset=[PRICE]).reset_index(drop=True)
    
    long_df.drop(columns = ["SizeRank",
                            "RegionType"], inplace = True)
    long_df.rename(columns = {
        "RegionID": REGION_ID,
        "RegionName": REGION_NAME,
        "StateName": STATE
    },
                   inplace = True)
    
    long_df = long_df[long_df[REGION_ID].isin(region_id_list)]

    return long_df

def parse_zhvi(
        condo_home_path: Path | str,
        single_family_home_path: Path | str,
        single_family_rental_path: Path | str,
        multi_family_rental_path: Path | str,
        region_id_list: list[str],
        x13_folder: str
) -> pd.DataFrame:
    condo_home_df = parse_zhvi_file(filepath = condo_home_path,
                                    region_id_list = region_id_list)
    single_family_home_df = parse_zhvi_file(filepath = single_family_home_path,
                                            region_id_list = region_id_list)
    single_family_rental_df = parse_zhvi_file(filepath = single_family_rental_path,
                                              region_id_list = region_id_list)
    multi_family_rental_df = parse_zhvi_file(filepath = multi_family_rental_path,
                                             region_id_list = region_id_list)
    
    COLUMNS_TO_GROUP_BY = [
        REGION_ID,
        REGION_NAME,
        STATE,
        TYPE
    ]

    COLUMNS_TO_SEASONALLY_ADJUST = [
        PRICE
    ]

    # Adding additional column to indicate which price type each value is representing.
    condo_home_df[TYPE] = "Condo/Co-op Home"
    single_family_home_df[TYPE] = "Single Family Home"
    single_family_rental_df[TYPE] = "Single Family Rental"
    multi_family_rental_df[TYPE] = "Multifamily Rental"
    condo_home_df[INTERPOLATED_COLUMN] = False
    single_family_home_df[INTERPOLATED_COLUMN] = False
    single_family_rental_df[INTERPOLATED_COLUMN] = False
    multi_family_rental_df[INTERPOLATED_COLUMN] = False

    # Converting frequency of all dataframes to quarterly:
    condo_home_df = convert_daily_monthly_to_quarterly(
        condo_home_df,
        group_columns = COLUMNS_TO_GROUP_BY
    )
    single_family_home_df = convert_daily_monthly_to_quarterly(
        single_family_home_df,
        group_columns = COLUMNS_TO_GROUP_BY
    )
    single_family_rental_df = convert_daily_monthly_to_quarterly(
        single_family_rental_df,
        group_columns = COLUMNS_TO_GROUP_BY
    )
    multi_family_rental_df = convert_daily_monthly_to_quarterly(
        multi_family_rental_df,
        group_columns = COLUMNS_TO_GROUP_BY
    )



    # The home prices need to be seasonally adjusted.
    list_of_condo_home_dataframes = [group for _, group in condo_home_df.groupby(COLUMNS_TO_GROUP_BY, sort = False)]
    list_of_seasonally_adjusted_condo_home_dataframes = []
    for quarterly_condo_home_df in list_of_condo_home_dataframes:
        # It is necessary to use linear interpolation for the missing 2009 value for Louisville, KY
        region_id = quarterly_condo_home_df[REGION_ID].iloc[0]
        if region_id == "394807": # region_id for Louisville, KY
            start_date = pd.to_datetime("2008-10-01", format = "%Y-%m-%d")
            q1_2009 = pd.to_datetime("2009-01-01", format = "%Y-%m-%d")
            end_date = pd.to_datetime("2009-04-01", format = "%Y-%m-%d")
            start_value = quarterly_condo_home_df.loc[quarterly_condo_home_df[DATE] == start_date, PRICE].item()
            end_value = quarterly_condo_home_df.loc[quarterly_condo_home_df[DATE] == end_date, PRICE].item()
            increment = (start_value - end_value) / 2
            q1_2009_interpolated_value = start_value - increment
            quarterly_condo_home_df.loc[quarterly_condo_home_df[DATE] == q1_2009, PRICE] = q1_2009_interpolated_value
            quarterly_condo_home_df.loc[quarterly_condo_home_df[DATE] == q1_2009, INTERPOLATED_COLUMN] = True

        seasonally_adjusted_quarterly_condo_home_df = seasonally_adjust_series(
            df = quarterly_condo_home_df,
            columns_to_seasonally_adjust = COLUMNS_TO_SEASONALLY_ADJUST,
            x13_folder = x13_folder
        )
        list_of_seasonally_adjusted_condo_home_dataframes.append(seasonally_adjusted_quarterly_condo_home_df)
        

    list_of_single_family_home_dataframes = [group for _, group in single_family_home_df.groupby(COLUMNS_TO_GROUP_BY, sort = False)]
    list_of_seasonally_adjusted_single_home_dataframes = []
    for quarterly_single_home_df in list_of_single_family_home_dataframes:
        # It is necessary to use linear interpolation for the missing 2005 Q2 value for Huntsville, AL
        region_id = quarterly_single_home_df[REGION_ID].iloc[0]
        if region_id == "394698": # region_id for Huntsville, Al
            start_date = pd.to_datetime("2005-01-01", format = "%Y-%m-%d")
            q1_2005 = pd.to_datetime("2005-04-01", format = "%Y-%m-%d")
            end_date = pd.to_datetime("2005-07-01", format = "%Y-%m-%d")
            start_value = quarterly_single_home_df.loc[quarterly_single_home_df[DATE] == start_date, PRICE].item()
            end_value = quarterly_single_home_df.loc[quarterly_single_home_df[DATE] == end_date, PRICE].item()
            increment = (start_value - end_value) / 2
            q1_2005_interpolated_value = start_value - increment
            quarterly_single_home_df.loc[quarterly_single_home_df[DATE] == q1_2005, PRICE] = q1_2005_interpolated_value
            quarterly_single_home_df.loc[quarterly_single_home_df[DATE] == q1_2005, INTERPOLATED_COLUMN] = True

        seasonally_adjusted_quarterly_single_home_df = seasonally_adjust_series(
            df = quarterly_single_home_df,
            columns_to_seasonally_adjust = COLUMNS_TO_SEASONALLY_ADJUST,
            x13_folder = x13_folder
        )
        list_of_seasonally_adjusted_single_home_dataframes.append(seasonally_adjusted_quarterly_single_home_df)

    condo_home_df = pd.concat(list_of_seasonally_adjusted_condo_home_dataframes, ignore_index = True)
    single_family_home_df = pd.concat(list_of_seasonally_adjusted_single_home_dataframes, ignore_index = True)

    return pd.concat([
        condo_home_df,
        single_family_home_df,
        single_family_rental_df,
        multi_family_rental_df
    ], ignore_index = True)