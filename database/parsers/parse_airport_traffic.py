"""The purpose of this file is to convert the annual frequency of airport traffic to quarterly and
combine all of the airport traffic files into a single dataframe."""

import pandas as pd
from pathlib import Path
from utility import convert_annual_to_quarterly

CITY_COLUMN = "City"
STATE_COLUMN = "State"
AIRPORT_COLUMN = "Airport"
ORIGINAL_AIRPORT_CODE_COLUMN = "Code"
AIRPORT_CODE_COLUMN = "airport_code"
YEAR_COLUMN = "Year"
ORIGINAL_TRAFFIC_TYPE_COLUMN = "Measure Names" # Column name is this way because all source data is an export from PowerBI
ORIGINAL_TRAFFIC_ANNUAL_TOTAL_COLUMN = "Measure Values" # Column name is this way because all source data is an export from PowerBI
TRAFFIC_TYPE_COLUMN = "traffic_type"
TRAFFIC_RATE_COLUMN = "traffic_annual_rate"
DATE_COLUMN = "date"

def parse_airport_traffic(airport_traffic_folder: str | Path) -> pd.DataFrame:
    # Guaranteeing that airport_traffic_folder is a Path, which can be iterated upon.
    airport_traffic_folder = Path(airport_traffic_folder)

    list_of_quarterly_airport_traffic_dataframes = []
    # Used Gemini Hydrogen 4.0 to find logic for iterating through subdirectories.
    for airport_traffic_file in airport_traffic_folder.iterdir():
        # The airport traffic folder should only contain files, so that is what this code will look for.
        if airport_traffic_file.is_file():
            # All the files I downloaded from the Bureau of Transportation Statistics PowerBI dashboard were of the .csv
            # format, so that is the only file extension this code will support.
            airport_traffic_data = pd.read_csv(airport_traffic_file)
            # It is necessary to create the date column ahead of time.
            airport_traffic_data[DATE_COLUMN] = pd.to_datetime(airport_traffic_data[YEAR_COLUMN], format = "%Y")
            airport_traffic_data.drop([YEAR_COLUMN], axis = 1, inplace = True)
            quarterly_airport_traffic_data = convert_annual_to_quarterly(df = airport_traffic_data,
                                                                         method = "interpolate",
                                                                         group_cols = [
                                                                             AIRPORT_COLUMN,
                                                                             ORIGINAL_AIRPORT_CODE_COLUMN,
                                                                             ORIGINAL_TRAFFIC_TYPE_COLUMN
                                                                         ])
            list_of_quarterly_airport_traffic_dataframes.append(quarterly_airport_traffic_data)
    
    all_quarterly_airport_traffic_data = pd.concat(list_of_quarterly_airport_traffic_dataframes, ignore_index = True)

    all_quarterly_airport_traffic_data.rename(columns = {ORIGINAL_TRAFFIC_TYPE_COLUMN: TRAFFIC_TYPE_COLUMN,
                                                         ORIGINAL_TRAFFIC_ANNUAL_TOTAL_COLUMN: TRAFFIC_RATE_COLUMN,
                                                         AIRPORT_COLUMN: AIRPORT_COLUMN.lower(),
                                                         ORIGINAL_AIRPORT_CODE_COLUMN: AIRPORT_CODE_COLUMN,
                                                         STATE_COLUMN: STATE_COLUMN.lower(),
                                                         CITY_COLUMN: CITY_COLUMN.lower()},
                                              inplace = True)

    return all_quarterly_airport_traffic_data