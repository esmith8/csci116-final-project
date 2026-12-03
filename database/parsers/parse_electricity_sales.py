import pandas as pd
from pathlib import Path
from utility import seasonally_adjust_dataframes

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