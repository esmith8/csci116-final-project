"""The purpose of this file is to convert the frequency of the monthly national park recreation visits data to
quarterly and return a single dataframe containing all national park visits data on a per-national park basis."""

import csv
import pandas as pd
from pathlib import Path

from utility import convert_daily_monthly_to_quarterly, seasonally_adjust_series

DATE_COLUMN = "date"
YEAR_COLUMN = "Year"
MONTH_COLUMN = "month"
VISITS_COLUMN = "total_visits"
PARK_NAME_COLUMN = "park_name"
ANNUAL_TOTAL_COLUMN = "AnnualTotal"
PERCENT_CHANGE_COLUMN = "Textbox4"

def parse_national_park_visits(national_park_recreational_visits_folder: str | Path,
                               x13_folder: str) -> pd.DataFrame:
    # Guaranteeing that national_park_recreational_visits_folder is a Path, which can be iterated upon.
    national_park_recreational_visits_folder = Path(national_park_recreational_visits_folder)

    list_of_national_park_visits_dataframes = []
    # Used Gemini Hydrogen 4.0 to find logic for iterating through subdirectories.
    for national_park_visits_file in national_park_recreational_visits_folder.iterdir():
        # The national park visits folder should only contain files, so that is what this code will look for.
        if national_park_visits_file.is_file():
            # Used Gemini Hydrogen 4.0 to reliably pull out the string containing the park name before creating
            # the corresponding recreational visit dataframe.
            with open(national_park_visits_file, mode="r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                next(reader)                   # Skip "LabelName"
                title = next(reader)[0]        # Capture the full title string
                rows_to_skip = reader.line_num # Exact physical lines consumed (3)

            # It is now necessary to extract the actual park name out of the title, as it is the only
            # piece of information needed from the variable.
            # It is possible for a split to be either at NP (for national parks) or NM (for national monuments)
            if "NP" in title:
                park_name = title.split("NP")[0].strip()
            elif "NM" in title:
                park_name = title.split("NM")[0].strip()
            else:
                raise ValueError(f"Unable to determine the park name given the following title: {title}")

            national_park_visits_data = pd.read_csv(
                national_park_visits_file,
                skiprows=3,
                thousands=",",  # Parses "2,480" into numeric integers instead of strings
            )

            # Even though the percent change column is usually "Textbox4", there is an instance of "Textbox5"
            # Additionally, some files don't have an annual total column.
            # To account for this, I used Gemini Hydrogen 4.0 to develop a list of columns to drop which
            # is meant to catch any and all annual and/or percent change column variations.
            original_column_list = list(national_park_visits_data.columns)
            columns_to_drop = [
                col for col in original_column_list
                if any(word in col.lower() for word in ("annual", "textbox"))
            ]

            # Used Gemini Hydrogen 4.0 to convert the format to long and drop unnecessary columns
            national_park_visits_data = national_park_visits_data.drop(columns=columns_to_drop, axis = 1).melt(
                id_vars=[YEAR_COLUMN],
                var_name=MONTH_COLUMN,
                value_name=VISITS_COLUMN,
            )

            # Creating date column from the year and month columns, used Gemini Hydrogen 4.0 for syntax
            national_park_visits_data["date"] = pd.to_datetime(
                national_park_visits_data[YEAR_COLUMN].astype(str) + "-" + national_park_visits_data[MONTH_COLUMN].astype(str),
                format="%Y-%b",
            )

            # The year and month columns are no longer necessary
            national_park_visits_data.drop([YEAR_COLUMN, MONTH_COLUMN], axis = 1, inplace = True)

            national_park_visits_quarterly = convert_daily_monthly_to_quarterly(df = national_park_visits_data,
                                                                                aggregation_function = "sum")
            
            national_park_visits_quarterly = seasonally_adjust_series(df = national_park_visits_quarterly,
                                                                      columns_to_seasonally_adjust=[VISITS_COLUMN],
                                                                      x13_folder = x13_folder,
                                                                      date_col = DATE_COLUMN)
            
            national_park_visits_quarterly[PARK_NAME_COLUMN] = park_name
            
            list_of_national_park_visits_dataframes.append(national_park_visits_quarterly)


    all_national_park_visits_data = pd.concat(list_of_national_park_visits_dataframes, ignore_index = True)
    
    return all_national_park_visits_data  