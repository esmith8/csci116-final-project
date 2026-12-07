import pandas as pd
from pathlib import Path
from utility import seasonally_adjust_dataframes, convert_daily_monthly_to_quarterly

# Existing columns
PERIOD = "period"
DUO_AREA = "duoarea"
AREA_NAME = "area-name"
PRODUCT = "product"
PRODUCT_NAME = "product-name"
PROCESS = "process"
PROCESS_NAME = "process-name"
SERIES = "series"
SERIES_DESCRIPTION = "series-description"
VALUE = "value"
UNITS = "units"

# New columns
DATE = "date"
STATE = "state" # Technically US isn't a state, but this is reflective of the majority of the dataset

COLUMNS_TO_DROP = [
    DUO_AREA,
    AREA_NAME,
    PRODUCT,
    PROCESS,
    SERIES,
    PERIOD
]

UNIQUE_COLUMNS = [
    STATE,
    PRODUCT_NAME,
    PROCESS_NAME,
    SERIES_DESCRIPTION,
    UNITS
]

COLUMNS_TO_SEASONALLY_ADJUST = [
    VALUE
]

COLUMN_RENAME_DICT = {
    PRODUCT_NAME: PRODUCT_NAME.replace("-", "_"),
    PROCESS_NAME: PROCESS_NAME.replace("-", "_"),
    SERIES_DESCRIPTION: SERIES_DESCRIPTION.replace("-", "_")
}

def parse_natural_gas_consumption(natural_gas_consumption_path: str | Path,
                                  x13_folder: str) -> pd.DataFrame:
    natural_gas_consumption_data = pd.read_excel(natural_gas_consumption_path)

    natural_gas_consumption_data[DATE] = pd.to_datetime(natural_gas_consumption_data[PERIOD], format = "%Y-%m")

    # Used Gemini Hydrogen 4.0 to remove the first character of every value in the DUOAREA column.
    # This is because the format is NUS (for US) and SXX (for state abbreviations)
    natural_gas_consumption_data[STATE] = natural_gas_consumption_data[DUO_AREA].str[1:]

    # Now that the new date column has been added, the columns which should be dropped can be dropped
    natural_gas_consumption_data.drop(columns = COLUMNS_TO_DROP, inplace = True)

    # Data is monthly, need to convert to quarterly
    natural_gas_consumption_data = convert_daily_monthly_to_quarterly(
        df = natural_gas_consumption_data,
        aggregation_function = "sum",
        date_column_name = DATE,
        group_columns = UNIQUE_COLUMNS
    )

    # Used Gemini Hydrogen 4.0 to remove rows beginning or ending with 0/NA values. This is because the most recent data is showing up as 0 (like 2026 Q1 and Q2),
    # so it is best to remove those rows from consideration. Additionally, other 0 values are linearly interpolated so the data doesn't have to be removed.
    def trim_and_interpolate_zeros_na(df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(DATE).reset_index(drop=True)
        valid_mask = df[VALUE].notna() & (df[VALUE] != 0)

        if not valid_mask.any():
            return df.iloc[0:0]

        first_valid_idx = valid_mask.idxmax()
        last_valid_idx = valid_mask[::-1].idxmax()
        df = df.loc[first_valid_idx:last_valid_idx].reset_index(drop=True)

        # Linearly interpolate any remaining interior 0/NA runs of arbitrary length
        df[VALUE] = (
            df[VALUE]
            .astype(float)
            .replace(0.0, float("nan"))
            .interpolate(method="linear")
        )
        return df

    # Used Gemini Hydrogen 4.0 to improve the speed of seasonal adjustment by using groupby and a new and improved
    # seasonal adjustment function which uses parallelization
    list_of_natural_gas_consumption_dataframes = [
        trimmed_group
        for _, group in natural_gas_consumption_data.groupby(UNIQUE_COLUMNS, sort = False)
        if not (trimmed_group := trim_and_interpolate_zeros_na(group)).empty
    ]

    list_of_seasonally_adjusted_natural_gas_consumption_dataframes = seasonally_adjust_dataframes(
        list_of_dataframes = list_of_natural_gas_consumption_dataframes,
        columns_to_seasonally_adjust = COLUMNS_TO_SEASONALLY_ADJUST,
        x13_folder = x13_folder,
        date_col = DATE
    )
    
    return pd.concat(list_of_seasonally_adjusted_natural_gas_consumption_dataframes, ignore_index = True).rename(columns=COLUMN_RENAME_DICT)