"""The purpose of this file is to convert the frequency of the monthly known offenses summary (2024 and earlier) to quarterly.
Additionally, the new quarterly data (2025 and later) is combined to find the total robbery, burglary, theft, and assault offenses
for each metropolitan statistical area (MSA).

It is assumed that the known_offenses_quarterly_folder only contains subdirectories which contain quarterly offense .xlsx files.
The code does not explicity check for other file formats (and .xlsx files with different contents) to ignore those files and will result in an error.

Additionally, the default file names used from the crime_etl_api_2025.py file should be kept, as the information for the associated quarter
is pulled from the filename itself, as I forgot to include the corresponding quarter as a column in the .xlsx file.
"""

import re
import pandas as pd
from datetime import datetime
from pathlib import Path
from utility import convert_daily_monthly_to_quarterly, seasonally_adjust_series

# Initializing constants which will be used throughout the script
SUMMARY_CITY_COLUMN = "address_city" # The city column saved for the summary file (2024 and earlier) is different than the newer files.
SUMMARY_STATE_COLUMN = "address_state" # The state column saved for the summary file (2024 and earlier) is different than the newer files.
SUMMARY_MSA_COLUMN = "population_1_msa"
SUMMARY_MURDER_COLUMN = "actual_murder"
SUMMARY_MANSLAUGHTER_COLUMN = "actual_manslaughter"
INTERPOLATED_COLUMN = "interpolated"
CITY_COLUMN = "city"
STATE_COLUMN = "state"
OFFENSE_TYPE_COLUMN = "offense_type"
OFFENSE_TOTAL_COLUMN = "offense_total" # Column to be used temporarily as a common indicator for totals, replaced with a more specific total column name later
MURDER_AND_MANSLAUGHTER_COLUMN = "actual_murder_and_manslaughter"
RAPE_COLUMN = "actual_rape_total"
ROBBERY_COLUMN_NAME = "actual_robbery_total"
BURGLARY_COLUMN_NAME = "actual_burglary_total"
MOTOR_VEHICLE_THEFT_COLUMN_NAME = "actual_motor_vehicle_theft_total"
ASSAULT_COLUMN_NAME = "actual_assault_aggravated"
THEFT_COLUMN_NAME = "actual_theft_total"
MODIFIED_TOTAL_VIOLENT_CRIME_COLUMN_NAME = "total_violent_crime"
TOTAL_PROPERTY_CRIME_COLUMN_NAME = "total_property_crime"
MODIFIED_TOTAL_CRIME_COLUMN_NAME = "total_crime"
YEAR_COLUMN = "year"
MONTH_COLUMN = "month"
DATE_COLUMN = "date"
MURDER_AND_MANSLAUGHTER_CODE = "09A"
RAPE_CODE = "11A"
ROBBERY_CODE = "120"
BURGLARY_CODE = "220"
MOTOR_VEHILE_THEFT_CODE = "240"
ASSAULT_CODE_LIST = [
    "13A", # Aggravated Assault, very serious bodily harm is done
    # "13B", # Simple Assault, an attempt was made but the harm isn't nearly as bad.
    # "13C" # Intimidation (Not included in assault total based on how it was aggregated in lines 15-17 of Jacob Kaplan's source code: https://github.com/jacobkap/crime_data/blob/master/R/utils/offenses_known_utils.R)
]
THEFT_CODE_LIST = [
    "23A", # Pocket-picking
    "23B", # Purse-snatching
    "23C", # Shoplifting
    "23D", # Theft From Building
    "23E", # Theft From Coin-Operated Machine or Device
    "23F", # Theft From Motor Vehicle
    "23G", # Theft of Motor Vehicle Parts or Accessories
    "23H" # All Other Larceny
]
# The violent crimes included in this list are the same crimes that Jacob Kaplan used to calculate the violent crime index.
VIOLENT_CRIME_COLUMN_LIST = [
    MURDER_AND_MANSLAUGHTER_COLUMN,
    RAPE_COLUMN,
    ROBBERY_COLUMN_NAME,
    ASSAULT_COLUMN_NAME
]
PROPERTY_CRIME_COLUMN_LIST = [
    BURGLARY_COLUMN_NAME,
    THEFT_COLUMN_NAME,
    MOTOR_VEHICLE_THEFT_COLUMN_NAME
]
# This list contains the final column subset desired from both dataframes
FINAL_COLUMN_LIST = [
    CITY_COLUMN,
    STATE_COLUMN,
    DATE_COLUMN,
    MURDER_AND_MANSLAUGHTER_COLUMN,
    RAPE_COLUMN,
    ROBBERY_COLUMN_NAME,
    ASSAULT_COLUMN_NAME,
    MODIFIED_TOTAL_VIOLENT_CRIME_COLUMN_NAME,
    BURGLARY_COLUMN_NAME,
    THEFT_COLUMN_NAME,
    MOTOR_VEHICLE_THEFT_COLUMN_NAME,
    TOTAL_PROPERTY_CRIME_COLUMN_NAME,
    MODIFIED_TOTAL_CRIME_COLUMN_NAME
]

COLUMNS_TO_SEASONALLY_ADJUST = [
    MODIFIED_TOTAL_VIOLENT_CRIME_COLUMN_NAME,
    TOTAL_PROPERTY_CRIME_COLUMN_NAME,
    MODIFIED_TOTAL_CRIME_COLUMN_NAME
]
SEASONAL_ADJUSTMENT_EXTENSION = "_sa"

def get_known_offenses_quarterly_df(known_offenses_summary_path: str | Path,
                                    known_offenses_quarterly_folder: str | Path,
                                    x13_folder: str | Path) -> pd.DataFrame:
    """This function returns a combined dataframe with data from the known offenses summary file (2024 and earlier)
    and the multiple new known offense files (2025 and later)."""
    quarterly_original = parse_known_offenses_summary(known_offenses_summary_path=known_offenses_summary_path)
    quarterly_new = parse_known_offenses_quarterly(known_offenses_quarterly_folder=known_offenses_quarterly_folder)
    # The first concatenation is necessary to ensure that all data from both dataframes can be subset/queried at once.
    known_offenses_quarterly_df = pd.concat([quarterly_original, quarterly_new], ignore_index = True)

    # It is necessary to change the dtype of columns which will contain interpolated values to float to appropriately
    # handle decimals (currently it is int and throwing warnings)
    # Only performing linear interpolation for total violent crime, total property crime, and total crime columns
    columns_to_interpolate = [MODIFIED_TOTAL_VIOLENT_CRIME_COLUMN_NAME,
                                TOTAL_PROPERTY_CRIME_COLUMN_NAME,
                                MODIFIED_TOTAL_CRIME_COLUMN_NAME]
    for column in columns_to_interpolate:
        known_offenses_quarterly_df[column] = known_offenses_quarterly_df[column].astype(float)

    # Seasonally adjusting total violent crime, total property crime, and total crime
    # But first, it is necessary to create city-state subsets and sort all rows by the date column
    # Used Gemini Hydrogen 4.0 to get a list of unique city and state combinations.
    list_of_seasonally_adjusted_dataframes = []
    unique_city_states = known_offenses_quarterly_df[[CITY_COLUMN, STATE_COLUMN]].drop_duplicates().to_numpy().tolist()
    for unique_city_state in unique_city_states:
        city = unique_city_state[0]
        state = unique_city_state[1]

        city_state_subset = known_offenses_quarterly_df[(known_offenses_quarterly_df[CITY_COLUMN] == city) &
                                                         (known_offenses_quarterly_df[STATE_COLUMN] == state)]
        
        city_state_subset = city_state_subset.sort_values(by=DATE_COLUMN) # Used Gemini Hydrogen 4.0 to sort the df by the date from earliest to latest

        city_state_subset[INTERPOLATED_COLUMN] = False # Initializing interpolated column to highlight interpolated values.

        # As seen in data_info/known_offenses_cities_with_no_seasonal_adjustment.xlsx, there are a few cities which require additional data cleaning.
        # Idaho Falls, ID does not require cleaning as the data is consistent for all dates and there are no 0 values.
        if city == "burlington" and state == "vt":
            # Numbers appear to be consistent from 1999-01-01 and later, so all earlier rows must be discarded
            city_state_subset = city_state_subset[city_state_subset[DATE_COLUMN] >= "1999-01-01"]
        elif city == "missoula" and state == "mt":
            # Consistent crime data begins from 2005-01-01 and later, so all earlier rows must be discarded.
            city_state_subset = city_state_subset[city_state_subset[DATE_COLUMN] >= "2005-01-01"]
        elif city == "birmingham" and state == "al":
            # Consistent crime data begins from 2011-01-01 and later, so all earlier rows must be discarded.
            city_state_subset = city_state_subset[city_state_subset[DATE_COLUMN] >= "2011-01-01"]
        elif city == "huntsville" and state == "al":
            # Just like Birmingham, consistent crime data begins from 2011-01-01 and later, so all earlier rows must be discarded.
            city_state_subset = city_state_subset[city_state_subset[DATE_COLUMN] >= "2011-01-01"]
        elif city == "miami" and state == "fl":
            # Unfortunately, most of Miami's crime data will be discarded as reporting doesn't appear to be consistent until 2025-01-01.
            # It will not be used for predictive purposes, but will still be relevant for comparing current crime rates among cities.
            city_state_subset = city_state_subset[city_state_subset[DATE_COLUMN] >= "2025-01-01"]
        elif city == "honolulu" and state == "hi":
            # The last two dates have values which are 0, reporting may be delayed by a few months or there's another
            # factor at play, either way it is worth evaluating (using a less hard-coded approach) if any of the 4 most
            # recent values are all 0 so they can be removed.
            dates_with_no_values = []
            city_state_subset_tail: pd.DataFrame = city_state_subset.tail(4) # Evaluating last 4 rows to see if they are empty
            for _, row in city_state_subset_tail.iterrows():
                row_date = row[DATE_COLUMN]
                # If the total number of crimes in this row in 0, it is entirely empty.
                if row[MODIFIED_TOTAL_CRIME_COLUMN_NAME] <= 0:
                    dates_with_no_values.append(row_date)

            # Used Gemini Hydrogen 4.0 for row exclusion logic
            city_state_subset = city_state_subset[~city_state_subset[DATE_COLUMN].isin(dates_with_no_values)]

            # Linear interpolation is necessary from 2013-04-01 to 2014-01-01 and from 2014-01-01 to 2014-10-01
            # as values between them are 0, likely due to a crime reporting issue or something similar.
            start_date = pd.to_datetime("2013-04-01", format = "%Y-%m-%d")
            date_after_start1 = pd.to_datetime("2013-07-01", format = "%Y-%m-%d")
            date_after_start2 = pd.to_datetime("2013-10-01", format = "%Y-%m-%d")
            middle_date = pd.to_datetime("2014-01-01", format = "%Y-%m-%d")
            date_before_end1 = pd.to_datetime("2014-04-01", format = "%Y-%m-%d")
            date_before_end2 = pd.to_datetime("2014-07-01", format = "%Y-%m-%d")
            end_date = pd.to_datetime("2014-10-01", format = "%Y-%m-%d")

            for column in columns_to_interpolate:
                # Used Gemini Hydrogen 4.0 for logic to get the necessary start, middle, and end values
                start_value = city_state_subset.loc[city_state_subset[DATE_COLUMN] == start_date, column].item()
                middle_value = city_state_subset.loc[city_state_subset[DATE_COLUMN] == middle_date, column].item()
                end_value = city_state_subset.loc[city_state_subset[DATE_COLUMN] == end_date, column].item()

                start_to_middle_increment = (start_value - middle_value) / 3
                date_after_start1_interpolated_value = start_value - start_to_middle_increment
                date_after_start2_interpolated_value = date_after_start1_interpolated_value - start_to_middle_increment

                middle_to_end_increment = (middle_value - end_value) / 3
                date_before_end1_interpolated_value = middle_value - middle_to_end_increment
                date_before_end2_interpolated_value = date_before_end1_interpolated_value - middle_to_end_increment

                # Used Gemini Hydrogen 4.0 for logic to update the individual values
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_after_start1, column] = date_after_start1_interpolated_value
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_after_start2, column] = date_after_start2_interpolated_value

                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_before_end1, column] = date_before_end1_interpolated_value
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_before_end2, column] = date_before_end2_interpolated_value

                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_after_start1, INTERPOLATED_COLUMN] = True
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_after_start2, INTERPOLATED_COLUMN] = True
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_before_end1, INTERPOLATED_COLUMN] = True
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == date_before_end2, INTERPOLATED_COLUMN] = True

        elif city == "san francisco" and state == "ca":
            # Reporting throughout the entire year of 2021 effectively ground to a halt for San Francisco, 
            # interpolating values based on the crime totals from the end of 2020 and the start of 2022.
            start_date = pd.to_datetime("2020-10-01", format = "%Y-%m-%d")
            q1_2021 = pd.to_datetime("2021-01-01", format = "%Y-%m-%d")
            q2_2021 = pd.to_datetime("2021-04-01", format = "%Y-%m-%d")
            q3_2021 = pd.to_datetime("2021-07-01", format = "%Y-%m-%d")
            q4_2021 = pd.to_datetime("2021-10-01", format = "%Y-%m-%d")
            end_date = pd.to_datetime("2022-01-01", format = "%Y-%m-%d")

            for column in columns_to_interpolate:
                # Used Gemini Hydrogen 4.0 for logic to get the necessary start, middle, and end values
                start_value = city_state_subset.loc[city_state_subset[DATE_COLUMN] == start_date, column].item()
                end_value = city_state_subset.loc[city_state_subset[DATE_COLUMN] == end_date, column].item()
                increment = (start_value - end_value) / 5
                q1_2021_interpolated_value = start_value - increment
                q2_2021_interpolated_value = q1_2021_interpolated_value - increment
                q3_2021_interpolated_value = q2_2021_interpolated_value - increment
                q4_2021_interpolated_value = q3_2021_interpolated_value - increment

                # Used Gemini Hydrogen 4.0 for logic to update the individual values
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q1_2021, column] = q1_2021_interpolated_value
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q2_2021, column] = q2_2021_interpolated_value
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q3_2021, column] = q3_2021_interpolated_value
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q4_2021, column] = q4_2021_interpolated_value

                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q1_2021, INTERPOLATED_COLUMN] = True
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q2_2021, INTERPOLATED_COLUMN] = True
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q3_2021, INTERPOLATED_COLUMN] = True
                city_state_subset.loc[city_state_subset[DATE_COLUMN] == q4_2021, INTERPOLATED_COLUMN] = True

        seasonally_adjusted_city_state_subset = seasonally_adjust_series(df = city_state_subset,
                                                                         columns_to_seasonally_adjust = COLUMNS_TO_SEASONALLY_ADJUST,
                                                                         x13_folder = x13_folder,
                                                                         date_col = DATE_COLUMN,
                                                                         sa_extension = SEASONAL_ADJUSTMENT_EXTENSION)
        
        list_of_seasonally_adjusted_dataframes.append(seasonally_adjusted_city_state_subset)

    known_offenses_quarterly_df = pd.concat(list_of_seasonally_adjusted_dataframes, ignore_index = True)
    known_offenses_quarterly_df.to_excel("final_test.xlsx", index = False)
    return known_offenses_quarterly_df

def add_summary_crime_columns(df: pd.DataFrame) -> pd.DataFrame:
    """This function is meant to add the total crimes, total violent crimes, and total property crimes columns to an input dataframe."""
    # Used Gemini Hydrogen 4.0 to find the sum function
    df[TOTAL_PROPERTY_CRIME_COLUMN_NAME] = df[PROPERTY_CRIME_COLUMN_LIST].sum(axis=1)
    df[MODIFIED_TOTAL_VIOLENT_CRIME_COLUMN_NAME] = df[VIOLENT_CRIME_COLUMN_LIST].sum(axis=1)
    df[MODIFIED_TOTAL_CRIME_COLUMN_NAME] = df[[TOTAL_PROPERTY_CRIME_COLUMN_NAME, MODIFIED_TOTAL_VIOLENT_CRIME_COLUMN_NAME]].sum(axis=1)

    # Subsetting to only keep necessary columns
    df = df[FINAL_COLUMN_LIST]
    return df

def parse_known_offenses_summary(known_offenses_summary_path: str | Path) -> pd.DataFrame:
    """This function parses the known offenses summary file (2024 and earlier) into a dataframe with the same column and aggregation
    format as the multiple new known offense files (2025 and later)."""
    # There should only be one sheet in the known offenses summary, so the default read_excel parameters should be sufficient.
    known_offenses_summary_data = pd.read_excel(known_offenses_summary_path)

    # Because murder and manslaughter are counted in separate columns in the 2024 and earlier dataset, but counted together for 2025 and later,
    # it is necessary to add the two columns together to create a murder and manslaughter column (which will concatenate correctly with 2025 and later data).
    known_offenses_summary_data[MURDER_AND_MANSLAUGHTER_COLUMN] = known_offenses_summary_data[[SUMMARY_MURDER_COLUMN, 
                                                                                               SUMMARY_MANSLAUGHTER_COLUMN]].sum(axis=1)

    # The data in the known offenses summary is already mostly cleaned, the only necessary steps are as follows:
    # 1. Rename the city columns to simply CITY_COLUMN and STATE_COLUMN
    known_offenses_summary_data.rename(columns = {SUMMARY_CITY_COLUMN: CITY_COLUMN,
                                                  SUMMARY_STATE_COLUMN: STATE_COLUMN}, 
                                       inplace = True)
    
    # 2. Convert the year and month columns to a single date column
    # Used Gemini Hydrogen 4.0 to make this conversion work.
    # The month column contains the full month's name in lowercase (for example, november)
    known_offenses_summary_data[DATE_COLUMN] = pd.to_datetime(
        known_offenses_summary_data[YEAR_COLUMN].astype(str) + "-" + known_offenses_summary_data[MONTH_COLUMN].str.strip(),
        format="%Y-%B",
    )
    known_offenses_summary_data.drop(columns = [YEAR_COLUMN,
                                                MONTH_COLUMN,
                                                SUMMARY_MSA_COLUMN, # MSA column is not needed either
                                                SUMMARY_MURDER_COLUMN, # Values are contained in MURDER_AND_MANSLAUGHTER_COLUMN
                                                SUMMARY_MANSLAUGHTER_COLUMN], # Values are contained in MURDER_AND_MANSLAUGHTER_COLUMN
                                     inplace = True)
    
    # 3. Convert the frequency from monthly to quarterly.
    known_offenses_summary_data_quarterly = convert_daily_monthly_to_quarterly(df = known_offenses_summary_data,
                                                                               aggregation_function = "sum",
                                                                               date_column_name = DATE_COLUMN,
                                                                               group_columns = [
                                                                                   CITY_COLUMN,
                                                                                   STATE_COLUMN
                                                                               ])

    # Only keeping necessary columns
    known_offenses_summary_data_quarterly = add_summary_crime_columns(known_offenses_summary_data_quarterly)
    
    return known_offenses_summary_data_quarterly


def parse_known_offenses_quarterly(known_offenses_quarterly_folder: str | Path) -> pd.DataFrame:
    """This function parses the multiple new known offense files (2025 and later) into a dataframe with the same column and aggregation
    format as the known offenses summary file (2024 and earlier)."""
    # Guaranteeing that known_offenses_quarterly_folder is a Path, which can be iterated upon.
    known_offenses_quarterly_folder = Path(known_offenses_quarterly_folder)

    list_of_murder_and_manslaughter_dataframes = []
    list_of_rape_dataframes = []
    list_of_robbery_dataframes = []
    list_of_burglary_dataframes = []
    list_of_motor_vehicle_theft_dataframes = []
    list_of_assault_dataframes = []
    list_of_theft_dataframes = []
    # Used Gemini Hydrogen 4.0 to find logic for iterating through subdirectories.
    for offense_folder in known_offenses_quarterly_folder.iterdir():
        # Ensuring that offense_folder is indeed a directory.
        if offense_folder.is_dir():
            print(f"Parsing folder for offense {offense_folder.name}")
            for known_offense_quarterly_path in offense_folder.iterdir():
                # Ensuring that known_offense_quarterly_path is indeed a file.
                if known_offense_quarterly_path.is_file():
                    quarterly_offense_df, offense_type = parse_quarterly_offense_file(known_offense_quarterly_path = known_offense_quarterly_path)

                    if offense_type == MURDER_AND_MANSLAUGHTER_CODE:
                        list_of_murder_and_manslaughter_dataframes.append(quarterly_offense_df)
                    elif offense_type == RAPE_CODE:
                        list_of_rape_dataframes.append(quarterly_offense_df)
                    elif offense_type == ROBBERY_CODE:
                        list_of_robbery_dataframes.append(quarterly_offense_df)
                    elif offense_type == BURGLARY_CODE:
                        list_of_burglary_dataframes.append(quarterly_offense_df)
                    elif offense_type == MOTOR_VEHILE_THEFT_CODE:
                        list_of_motor_vehicle_theft_dataframes.append(quarterly_offense_df)
                    elif offense_type in ASSAULT_CODE_LIST:
                        list_of_assault_dataframes.append(quarterly_offense_df)
                    elif offense_type in THEFT_CODE_LIST:
                        list_of_theft_dataframes.append(quarterly_offense_df)

    # It is now necessary to aggregate all dataframes to create one total for each city and state combination.
    def aggregate_total_offense_df(df_list: list[pd.DataFrame], total_column_name: str) -> pd.DataFrame:
        # It is necessary to first concatenate all of the dataframes into one, after which aggregation will take place.
        concatenated_df = pd.concat(df_list, ignore_index = True)
        total_df = pd.DataFrame(concatenated_df.groupby([CITY_COLUMN, 
                                                         STATE_COLUMN, 
                                                        #  YEAR_COLUMN, 
                                                        #  MONTH_COLUMN,
                                                         DATE_COLUMN], as_index=False)[OFFENSE_TOTAL_COLUMN].sum())
        total_df.rename(columns = {OFFENSE_TOTAL_COLUMN: total_column_name}, inplace = True)
        return total_df
    
    total_murder_and_manslaughter_df = aggregate_total_offense_df(list_of_murder_and_manslaughter_dataframes, MURDER_AND_MANSLAUGHTER_COLUMN)
    total_rape_df = aggregate_total_offense_df(list_of_rape_dataframes, RAPE_COLUMN)
    total_robbery_df = aggregate_total_offense_df(list_of_robbery_dataframes, ROBBERY_COLUMN_NAME)
    total_burglary_df = aggregate_total_offense_df(list_of_burglary_dataframes, BURGLARY_COLUMN_NAME)
    total_motor_vehicle_theft_df = aggregate_total_offense_df(list_of_motor_vehicle_theft_dataframes, MOTOR_VEHICLE_THEFT_COLUMN_NAME)
    total_assault_df = aggregate_total_offense_df(list_of_assault_dataframes, ASSAULT_COLUMN_NAME)
    total_theft_df = aggregate_total_offense_df(list_of_theft_dataframes, THEFT_COLUMN_NAME)
    total_df_list = [
        total_murder_and_manslaughter_df,
        total_rape_df,
        total_robbery_df,
        total_burglary_df,
        total_motor_vehicle_theft_df,
        total_assault_df,
        total_theft_df
    ]
    MERGE_KEYS = [CITY_COLUMN,
                  STATE_COLUMN,
                #   YEAR_COLUMN,
                #   MONTH_COLUMN,
                  DATE_COLUMN]

    # Used Gemini Hydrogen 4.0 to make it easier to outer merge all of the dataframes at once (instead of multiple uses of merge)
    total_quarterly_offense_df = (
        pd.concat([df.set_index(MERGE_KEYS) for df in total_df_list], axis = 1)
        .fillna(0)
        .reset_index()
    )

    total_quarterly_offense_df = add_summary_crime_columns(total_quarterly_offense_df)

    return total_quarterly_offense_df


def parse_quarterly_offense_file(known_offense_quarterly_path: Path) -> tuple[pd.DataFrame, str]:
    """Returns an aggregated offense total for a given file and the corresponding offense type."""
    # Because I forgot to include the quarter that this data represents in the file itself, the 
    # quarter must be parsed from the file name.
    # Used Gemini Hydrogen 4.0 for re.search logic, as regex is the bane of my existence.
    # offense[^_]*_ — matches offense plus any offense code (like 13A) up to the underscore, ignoring everything before offense.
    # (\d{2}-\d{4}) — captures each MM-YYYY date into separate groups.
    # _to_ — matches the separator between the two dates.
    quarterly_offense_filename = known_offense_quarterly_path.name
    match = re.search(r"offense[^_]*_(\d{2}-\d{4})_to_(\d{2}-\d{4})", quarterly_offense_filename)
    if match:
        start_str, end_str = match.groups()
        # Only the date of the first day of the month/year is needed as all quarters are matched based on the 
        # first date of that quarter's month
        quarter_start_date = datetime.strptime(start_str, "%m-%Y")
        month, year = start_str.split("-") # Format is "mm-YYYY"
        month = int(month)
        year = int(year)

    print(f"Parsing File: {known_offense_quarterly_path}")
    # There should only be one sheet in the known offense file, so the default pd.read_excel parameters should be sufficient.
    # Used Gemini Hydrogen 4.0 for file extension logic, which will allow for this function to handle both .csv and .xlsx files appropriately.
    file_ext = Path(known_offense_quarterly_path).suffix.lower()
    if file_ext == ".csv":
        offense_data = pd.read_csv(known_offense_quarterly_path)
    elif file_ext == ".xlsx":
        offense_data = pd.read_excel(known_offense_quarterly_path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file format: {known_offense_quarterly_path}")

    # Used Gemini Hydrogen 4.0 to find the offense column name, as it changes based on the offense (such as offense13A or offense23C)
    matches = [col for col in offense_data.columns if col.startswith("offense")]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 offense column, found: {matches}")

    offense_col = matches[0]
    offense_type = offense_col.replace("offense", "").strip() # Format for offense code is "offenseXXX"

    # Used Gemini Hydrogen 4.0 for getting groupby aggregation syntax
    total_offenses_by_city_and_state = pd.DataFrame(offense_data.groupby([CITY_COLUMN, STATE_COLUMN], as_index=False)[offense_col].sum())

    total_offenses_by_city_and_state[OFFENSE_TYPE_COLUMN] = offense_type
    # total_offenses_by_city_and_state[YEAR_COLUMN] = year
    # total_offenses_by_city_and_state[MONTH_COLUMN] = month
    total_offenses_by_city_and_state[DATE_COLUMN] = quarter_start_date

    total_offenses_by_city_and_state.rename(columns = {offense_col: OFFENSE_TOTAL_COLUMN}, inplace = True)

    return total_offenses_by_city_and_state, offense_type
