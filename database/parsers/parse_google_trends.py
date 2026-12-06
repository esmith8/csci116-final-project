"""The purpose of this file is to convert the frequency of the monthly google trends data to quarterly and
return a single dataframe containing all google trend data on a per-city basis."""

import pandas as pd
from pathlib import Path

from utility import convert_daily_monthly_to_quarterly, seasonally_adjust_dataframes

ORIGINAL_DATE_COLUMN = "Time"
DATE_COLUMN = "date"
CITY_COLUMN = "city"
STATE_COLUMN = "state"
INTEREST_COLUMN = "relative_interest"

def parse_google_trends(google_trends_folder: str | Path,
                        x13_folder: str | Path) -> pd.DataFrame:
    # Guaranteeing that google_trends_folder is a Path, which can be iterated upon.
    google_trends_folder = Path(google_trends_folder)

    list_of_quarterly_google_trends_dataframes = []
    # Used Gemini Hydrogen 4.0 to find logic for iterating through subdirectories.
    for google_trends_file in google_trends_folder.iterdir():
        # The google trends folder should only contain files, so that is what this code will look for.
        if google_trends_file.is_file():
            # All the files I downloaded from the Google Trends websites were .csv files, so that is the only file this code will support.
            google_trends_data = pd.read_csv(google_trends_file)
            # The google trends data only contains two columns: the original date and the interest value
            
            city = list(google_trends_data.columns)[-1] # The name of the city is the name of the last column
            state = google_trends_file.stem.upper().split("_")[-1] # The state abbreviation is at the end of the filename

            google_trends_data[DATE_COLUMN] = pd.to_datetime(google_trends_data[ORIGINAL_DATE_COLUMN], format = "%Y-%m-%d")
            google_trends_data.drop(ORIGINAL_DATE_COLUMN, axis = 1, inplace = True)

            # Default parameters of "mean" and "date" are sufficient.
            google_trends_data_quarterly = convert_daily_monthly_to_quarterly(df = google_trends_data)

            google_trends_data_quarterly.rename(columns = {city: INTEREST_COLUMN}, inplace = True)
            google_trends_data_quarterly[CITY_COLUMN] = city
            google_trends_data_quarterly[STATE_COLUMN] = state
            
            list_of_quarterly_google_trends_dataframes.append(google_trends_data_quarterly)

    # Seasonally adjusting google trends data just in case
    list_of_quarterly_google_trends_dataframes = seasonally_adjust_dataframes(
        list_of_dataframes = list_of_quarterly_google_trends_dataframes,
        columns_to_seasonally_adjust = [INTEREST_COLUMN],
        x13_folder = x13_folder,
        date_col = DATE_COLUMN
    )

    all_quarterly_google_trends_data = pd.concat(list_of_quarterly_google_trends_dataframes, ignore_index = True)
    return all_quarterly_google_trends_data    