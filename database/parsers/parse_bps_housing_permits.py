"""The purpose of this file is to parse the master building permit survey file to get housing permit time series for all MSAs of interest."""

import pandas as pd
from datetime import datetime
from pathlib import Path
from utility import seasonally_adjust_series, convert_daily_monthly_to_quarterly, connect_qcew_crosswalk_with_metro_mappings

################ BPS Columns of interest ################

## Metadata
COUNTY_CODE = "FIPS_COUNTY_5_DIGITS"
YEAR = "YEAR"
MONTH = "MONTH"
PERIOD = "PERIOD"
SOURCE_CODE = "SOURCE_CODE"

## New Metadata
MSA_CODE = "MSA_CODE"

## Estimates With Imputation
BLDGS_1_UNIT = "BLDGS_1_UNIT"
BLDGS_2_UNITS = "BLDGS_2_UNITS"
BLDGS_3_4_UNITS = "BLDGS_3_4_UNITS"
BLDGS_5_UNITS = "BLDGS_5_UNITS"
TOTAL_BLDGS = "TOTAL_BLDGS"
TOTAL_UNITS = "TOTAL_UNITS"
TOTAL_VALUE = "TOTAL_VALUE"
UNITS_1_UNIT = "UNITS_1_UNIT"
UNITS_2_UNITS = "UNITS_2_UNITS"
UNITS_3_4_UNITS = "UNITS_3_4_UNITS"
UNITS_5_UNITS = "UNITS_5_UNITS"
VALUE_1_UNIT = "VALUE_1_UNIT"
VALUE_2_UNITS = "VALUE_2_UNITS"
VALUE_3_4_UNITS = "VALUE_3_4_UNITS"
VALUE_5_UNITS = "VALUE_5_UNITS"

## Reported Only Data
BLDGS_1_UNIT_REP = "BLDGS_1_UNIT_REP"
BLDGS_2_UNITS_REP = "BLDGS_2_UNITS_REP"
BLDGS_3_4_UNITS_REP = "BLDGS_3_4_UNITS_REP"
BLDGS_5_UNITS_REP = "BLDGS_5_UNITS_REP"
TOTAL_BLDGS_REP = "TOTAL_BLDGS_REP"
TOTAL_UNITS_REP = "TOTAL_UNITS_REP"
TOTAL_VALUE_REP = "TOTAL_VALUE_REP"
UNITS_1_UNIT_REP = "UNITS_1_UNIT_REP"
UNITS_2_UNITS_REP = "UNITS_2_UNITS_REP"
UNITS_3_4_UNITS_REP = "UNITS_3_4_UNITS_REP"
UNITS_5_UNITS_REP = "UNITS_5_UNITS_REP"
VALUE_1_UNIT_REP = "VALUE_1_UNIT_REP"
VALUE_2_UNITS_REP = "VALUE_2_UNITS_REP"
VALUE_3_4_UNITS_REP = "VALUE_3_4_UNITS_REP"
VALUE_5_UNITS_REP = "VALUE_5_UNITS_REP"

################ BPS Columns of interest ################

DATE = "date"

COLUMNS_TO_SUM = [
    BLDGS_1_UNIT,
    BLDGS_2_UNITS,
    BLDGS_3_4_UNITS,
    BLDGS_5_UNITS,
    TOTAL_BLDGS,
    TOTAL_UNITS,
    TOTAL_VALUE,
    UNITS_1_UNIT,
    UNITS_2_UNITS,
    UNITS_3_4_UNITS,
    UNITS_5_UNITS,
    VALUE_1_UNIT,
    VALUE_2_UNITS,
    VALUE_3_4_UNITS,
    VALUE_5_UNITS,

    ## Reported Only Data
    BLDGS_1_UNIT_REP,
    BLDGS_2_UNITS_REP,
    BLDGS_3_4_UNITS_REP,
    BLDGS_5_UNITS_REP,
    TOTAL_BLDGS_REP,
    TOTAL_UNITS_REP,
    TOTAL_VALUE_REP,
    UNITS_1_UNIT_REP,
    UNITS_2_UNITS_REP,
    UNITS_3_4_UNITS_REP,
    UNITS_5_UNITS_REP,
    VALUE_1_UNIT_REP,
    VALUE_2_UNITS_REP,
    VALUE_3_4_UNITS_REP,
    VALUE_5_UNITS_REP,
]

def parse_bps_housing_permits(bps_housing_permits_path: str | Path, 
                              qcew_crosswalk_path: str | Path,
                              metro_mappings_path: str | Path,
                              x13_folder: str) -> pd.DataFrame:
    
    msa_codes_of_interest, county_to_msa_dict = connect_qcew_crosswalk_with_metro_mappings(qcew_crosswalk_path = qcew_crosswalk_path,
                                                                                           metro_mappings_path = metro_mappings_path)
    
    # bps_housing_permits_data = pd.read_csv(bps_housing_permits_path)

    # # Only interested in Monthly data, not Year-to-date or Annual.
    # # Only keeping rows with county codes relevant to MSA-level data.
    # bps_housing_permits_data = bps_housing_permits_data[(bps_housing_permits_data[PERIOD] == "Monthly") &
    #                                                     (bps_housing_permits_data[COUNTY_CODE].isin(list(county_to_msa_dict.keys())))]

    # Used Gemini Hydrogen 4.0 to more efficiently read in bps_housing_permits_data because of how many rows there are.
    valid_counties = set(county_to_msa_dict.keys())
    chunks = []
    for chunk in pd.read_csv(bps_housing_permits_path, 
                             chunksize=100_000,
                             dtype = {COUNTY_CODE: str}):
        filtered = chunk[
            (chunk[PERIOD] == "Monthly") &
            (chunk[COUNTY_CODE].isin(valid_counties))
        ]
        chunks.append(filtered)

    bps_housing_permits_data = pd.concat(chunks, ignore_index=True)
    
    # Used Gemini Hydrogen 4.0 to find the map function to create a new column based on the dictionary key-value pairs.
    bps_housing_permits_data[MSA_CODE] = bps_housing_permits_data[COUNTY_CODE].map(county_to_msa_dict)

    list_of_complete_dataframes = []
    for msa_code in msa_codes_of_interest:
        list_of_msa_dataframes = []
        bps_housing_permits_msa_subset = bps_housing_permits_data[bps_housing_permits_data[MSA_CODE] == msa_code]
        # It is necessary to iterate through each quarter in the dataframe to get quarterly MSA-level values.
        unique_year_month_combinations = bps_housing_permits_msa_subset[[YEAR, MONTH]].drop_duplicates().to_numpy().tolist()
        for unique_year_month in unique_year_month_combinations:
            year = unique_year_month[0]
            month = unique_year_month[1]

            msa_df_year_month_subset = bps_housing_permits_msa_subset[(bps_housing_permits_msa_subset[YEAR] == year) &
                                                                      (bps_housing_permits_msa_subset[MONTH] == month)]
            
            summed_column_values = [
                msa_df_year_month_subset[column].sum() for column in COLUMNS_TO_SUM
            ]

            # Initializing single row dataframe using only the summed column values, used Gemini Hydrogen 4.0 for syntax
            msa_df = pd.DataFrame([summed_column_values], columns = COLUMNS_TO_SUM)

            # Including additional identifying variables of interest
            msa_df[MSA_CODE] = msa_code
            msa_df[DATE] = pd.to_datetime(f"{year}-{month}-01")

            list_of_msa_dataframes.append(msa_df)
        
        full_msa_df = pd.concat(list_of_msa_dataframes, ignore_index = True)

        # It is important to convert the current MSA df from monthly to quarterly before attempting seasonal adjustment
        full_msa_df = convert_daily_monthly_to_quarterly(df = full_msa_df,
                                                         aggregation_function = "sum",
                                                         date_column_name = DATE,
                                                         group_columns = [
                                                             MSA_CODE
                                                         ])

        try:
            seasonally_adjusted_msa_df = seasonally_adjust_series(df = full_msa_df,
                                                                  columns_to_seasonally_adjust = COLUMNS_TO_SUM,
                                                                  x13_folder = x13_folder,
                                                                  date_col = DATE)
            list_of_complete_dataframes.append(seasonally_adjusted_msa_df)
        except AttributeError as e:
            # There was inconsistency between dates/quarters for this MSA and industry code combination.
            # Skipping over this to continue seasonal adjustment for other series.
            list_of_complete_dataframes.append(full_msa_df)

    # It is now necessary to concatenate all MSA dataframes into one combined dataframe for the final output
    full_bps_housing_permits_dataframe = pd.concat(list_of_complete_dataframes, ignore_index = True)

    # Seasonal adjustment caused some values to go lower than 0, used Gemini Hydrogen 4.0 to convert these values to 0 since less than 0 isn't possible.
    num_cols = full_bps_housing_permits_dataframe.select_dtypes(include=["int", "float"]).columns
    full_bps_housing_permits_dataframe[num_cols] = full_bps_housing_permits_dataframe[num_cols].clip(lower=0)

    return full_bps_housing_permits_dataframe