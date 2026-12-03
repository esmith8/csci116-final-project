import pandas as pd
from datetime import datetime
from pathlib import Path
from utility import seasonally_adjust_series, seasonally_adjust_dataframes
from concurrent.futures import ThreadPoolExecutor

# Existing columns
PERIOD = "period"
STATE_ABBR = "stateid"
STATE_FULL = "stateDescription"
SECTOR_ABBR = "sectorid"
SECTOR_FULL = "sectorName"
CUSTOMERS = "customers"
PRICE = "price"
REVENUE = "revenue"
SALES = "sales"
CUSTOMERS_UNITS = "customers-units"
PRICE_UNITS = "price-units"
REVENUE_UNITS = "revenue-units"
SALES_UNITS = "sales-units"

# New columns
DATE = "date"

COLUMNS_TO_DROP = [
    STATE_FULL,
    SECTOR_ABBR,
    PERIOD
]

UNIQUE_COLUMNS = [
    STATE_ABBR,
    SECTOR_FULL,
    CUSTOMERS_UNITS,
    PRICE_UNITS,
    REVENUE_UNITS,
    SALES_UNITS
]

COLUMNS_TO_SEASONALLY_ADJUST = [
    CUSTOMERS,
    PRICE,
    REVENUE,
    SALES
]

COLUMN_RENAME_DICT = {
    CUSTOMERS_UNITS: CUSTOMERS_UNITS.replace("-", "_"),
    PRICE_UNITS: PRICE_UNITS.replace("-", "_"),
    REVENUE_UNITS: REVENUE_UNITS.replace("-", "_"),
    SALES_UNITS: SALES_UNITS.replace("-", "_"),
    STATE_ABBR: "state",
    SECTOR_FULL: "sector"
}

def parse_electricity_sales(electricity_sales_path: str | Path,
                            x13_folder: str) -> pd.DataFrame:
    electricity_sales_data = pd.read_excel(electricity_sales_path)

    # According to Gemini Hydrogen 4.0, the YYYY-Q# string format is natively parseable by pd.to_datetime
    electricity_sales_data[DATE] = pd.to_datetime(electricity_sales_data[PERIOD])

    # Now that the new date column has been added, the columns which should be dropped can be dropped
    electricity_sales_data.drop(columns = COLUMNS_TO_DROP, inplace = True)

    # # Seasonally adjusting customers, price, revenue, and sales
    # unique_row_combinations = electricity_sales_data[UNIQUE_COLUMNS].drop_duplicates().to_numpy().tolist()
    # list_of_seasonally_adjusted_dataframes = []
    # for unique_row_combination in unique_row_combinations:
    #     state = unique_row_combination[0]
    #     sector = unique_row_combination[1]
    #     customer_unit = unique_row_combination[2]
    #     price_unit = unique_row_combination[3]
    #     revenue_unit = unique_row_combination[4]
    #     sales_unit = unique_row_combination[5]

    #     electricity_sales_subset = electricity_sales_data[
    #         (electricity_sales_data[STATE_ABBR] == state) &
    #         (electricity_sales_data[SECTOR_FULL] == sector) &
    #         (electricity_sales_data[CUSTOMERS_UNITS] == customer_unit) &
    #         (electricity_sales_data[PRICE_UNITS] == price_unit) &
    #         (electricity_sales_data[REVENUE_UNITS] == revenue_unit) &
    #         (electricity_sales_data[SALES_UNITS] == sales_unit)
    #     ]

    #     electricity_sales_sa = seasonally_adjust_series(
    #         df = electricity_sales_subset,
    #         columns_to_seasonally_adjust = COLUMNS_TO_SEASONALLY_ADJUST,
    #         x13_folder = x13_folder,
    #         date_col = DATE
    #     )

    #     list_of_seasonally_adjusted_dataframes.append(electricity_sales_sa)

    # return pd.concat(list_of_seasonally_adjusted_dataframes, ignore_index = True).rename(columns = COLUMN_RENAME_DICT)

    # Used Gemini Hydrogen 4.0 to improve the speed of seasonal adjustment by using groupby and a new and improved
    # seasonal adjustment function which uses parallelization
    list_of_electricity_sales_dataframes = [group for _, group in electricity_sales_data.groupby(UNIQUE_COLUMNS, sort = False)]

    list_of_seasonally_adjusted_electricity_sales_dataframes = seasonally_adjust_dataframes(
        list_of_dataframes = list_of_electricity_sales_dataframes,
        columns_to_seasonally_adjust = COLUMNS_TO_SEASONALLY_ADJUST,
        x13_folder = x13_folder,
        date_col = DATE
    )
    
    return pd.concat(list_of_seasonally_adjusted_electricity_sales_dataframes, ignore_index = True).rename(columns=COLUMN_RENAME_DICT)