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

    # Alaska has NA customer and revenue values for the entirety of the year 2016, linear interpolation will be used to resolve this issue.
    q4_2015 = pd.to_datetime("2015-10-01", format = "%Y-%m-%d")
    q1_2016 = pd.to_datetime("2016-01-01", format = "%Y-%m-%d")
    q2_2016 = pd.to_datetime("2016-04-01", format = "%Y-%m-%d")
    q3_2016 = pd.to_datetime("2016-07-01", format = "%Y-%m-%d")
    q4_2016 = pd.to_datetime("2016-10-01", format = "%Y-%m-%d")
    q1_2017 = pd.to_datetime("2017-01-01", format = "%Y-%m-%d")
    for column in [CUSTOMERS, REVENUE, SALES]: # Missing all of 2016 data for residential
        start_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q4_2015) & 
                                                 (electricity_sales_data[STATE_ABBR] == "AK") &
                                                 (electricity_sales_data[SECTOR_FULL] == "residential"), column].item()
        end_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q1_2017) & 
                                                 (electricity_sales_data[STATE_ABBR] == "AK") &
                                                 (electricity_sales_data[SECTOR_FULL] == "residential"), column].item()
        increment = (start_value - end_value) / 5
        q1_2016_interpolated_value = start_value - increment
        q2_2016_interpolated_value = q1_2016_interpolated_value - increment
        q3_2016_interpolated_value = q2_2016_interpolated_value - increment
        q4_2016_interpolated_value = q3_2016_interpolated_value - increment
        electricity_sales_data.loc[(electricity_sales_data[DATE] == q1_2016) & 
                                   (electricity_sales_data[STATE_ABBR] == "AK") &
                                   (electricity_sales_data[SECTOR_FULL] == "residential"), column] = q1_2016_interpolated_value
        electricity_sales_data.loc[(electricity_sales_data[DATE] == q2_2016) & 
                                   (electricity_sales_data[STATE_ABBR] == "AK") &
                                   (electricity_sales_data[SECTOR_FULL] == "residential"), column] = q2_2016_interpolated_value
        electricity_sales_data.loc[(electricity_sales_data[DATE] == q3_2016) & 
                                   (electricity_sales_data[STATE_ABBR] == "AK") &
                                   (electricity_sales_data[SECTOR_FULL] == "residential"), column] = q3_2016_interpolated_value
        electricity_sales_data.loc[(electricity_sales_data[DATE] == q4_2016) & 
                                   (electricity_sales_data[STATE_ABBR] == "AK") &
                                   (electricity_sales_data[SECTOR_FULL] == "residential"), column] = q4_2016_interpolated_value
        
        # Repeating the same logic for "all sectors" but only for customers and revenue
        if column == CUSTOMERS or column == REVENUE:
            start_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q4_2015) & 
                                                    (electricity_sales_data[STATE_ABBR] == "AK") &
                                                    (electricity_sales_data[SECTOR_FULL] == "all sectors"), column].item()
            end_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q1_2017) & 
                                                    (electricity_sales_data[STATE_ABBR] == "AK") &
                                                    (electricity_sales_data[SECTOR_FULL] == "all sectors"), column].item()
            increment = (start_value - end_value) / 5
            q1_2016_interpolated_value = start_value - increment
            q2_2016_interpolated_value = q1_2016_interpolated_value - increment
            q3_2016_interpolated_value = q2_2016_interpolated_value - increment
            q4_2016_interpolated_value = q3_2016_interpolated_value - increment
            electricity_sales_data.loc[(electricity_sales_data[DATE] == q1_2016) & 
                                    (electricity_sales_data[STATE_ABBR] == "AK") &
                                    (electricity_sales_data[SECTOR_FULL] == "all sectors"), column] = q1_2016_interpolated_value
            electricity_sales_data.loc[(electricity_sales_data[DATE] == q2_2016) & 
                                    (electricity_sales_data[STATE_ABBR] == "AK") &
                                    (electricity_sales_data[SECTOR_FULL] == "all sectors"), column] = q2_2016_interpolated_value
            electricity_sales_data.loc[(electricity_sales_data[DATE] == q3_2016) & 
                                    (electricity_sales_data[STATE_ABBR] == "AK") &
                                    (electricity_sales_data[SECTOR_FULL] == "all sectors"), column] = q3_2016_interpolated_value
            electricity_sales_data.loc[(electricity_sales_data[DATE] == q4_2016) & 
                                    (electricity_sales_data[STATE_ABBR] == "AK") &
                                    (electricity_sales_data[SECTOR_FULL] == "all sectors"), column] = q4_2016_interpolated_value

    # The 2016 Q3 value must also be interpolated for residential price        
    start_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q2_2016) & 
                                                 (electricity_sales_data[STATE_ABBR] == "AK") &
                                                 (electricity_sales_data[SECTOR_FULL] == "residential"), column].item()
    end_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q4_2016) & 
                                                (electricity_sales_data[STATE_ABBR] == "AK") &
                                                (electricity_sales_data[SECTOR_FULL] == "residential"), column].item()
    increment = (start_value - end_value) / 2
    q3_2016_interpolated_value = start_value - increment
    electricity_sales_data.loc[(electricity_sales_data[DATE] == q3_2016) & 
                                (electricity_sales_data[STATE_ABBR] == "AK") &
                                (electricity_sales_data[SECTOR_FULL] == "residential"), PRICE] = q3_2016_interpolated_value
    
    # The 2024 Q4 commercial customers, revenue, and sales values must also be interpolated for Rhode Island
    q3_2024 = pd.to_datetime("2024-07-01", format = "%Y-%m-%d")
    q4_2024 = pd.to_datetime("2024-10-01", format = "%Y-%m-%d")
    q1_2025 = pd.to_datetime("2025-01-01", format = "%Y-%m-%d")
    for column in [CUSTOMERS, REVENUE, SALES]:
        start_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q3_2024) & 
                                                 (electricity_sales_data[STATE_ABBR] == "RI") &
                                                 (electricity_sales_data[SECTOR_FULL] == "commercial"), column].item()
        end_value = electricity_sales_data.loc[(electricity_sales_data[DATE] == q1_2025) & 
                                                    (electricity_sales_data[STATE_ABBR] == "RI") &
                                                    (electricity_sales_data[SECTOR_FULL] == "commercial"), column].item()
        increment = (start_value - end_value) / 2
        q4_2024_interpolated_value = start_value - increment
        electricity_sales_data.loc[(electricity_sales_data[DATE] == q4_2024) & 
                                    (electricity_sales_data[STATE_ABBR] == "RI") &
                                    (electricity_sales_data[SECTOR_FULL] == "commercial"), column] = q4_2024_interpolated_value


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