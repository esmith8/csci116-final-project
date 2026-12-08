"""The purpose of this file is to save a dataframe containing QCEW industry data by MSA."""

import re
import pandas as pd
from datetime import datetime
from pathlib import Path
from utility import seasonally_adjust_series, connect_qcew_crosswalk_with_metro_mappings

# QCEW Industries of interest
# Unfortunately, the number of files in the QCEW dataset is too large to process all at once. The initial code I wrote to loop through all of the
# industry codes in the data has been running for >12 hours, which is not sustainable. To resolve this, I will only keep the files where at least one
# of the items in the list below is in the filename. I'm evaluating based on the filename instead of dataframe to reduce the impact on run time, and because
# the filenames pulled from QCEW are consistent.
# Gemini Hydrogen 4.0 was used to identify additional high-profile industries of interest, although some were selected by yours truly.
INDUSTRIES_OF_INTEREST = [
    "10 Total, all industries",
    "21 Mining, quarrying, and oil and gas extraction",
    "23 Construction",
    "31-33 Manufacturing",
    "48-49 Transportation and warehousing",
    "51 Information",
    "52 Finance and insurance",
    "53 Real estate and rental and leasing",
    "54 Professional and technical services",
    "55 Management of companies and enterprises",
    "61 Educational services",
    "62 Health care and social assistance",
    "72 Accommodation and food services",
    "236 Construction of buildings",
]

# metro_mappings columns
QCEW_MSA_CODE = "qcew_msa_code"

# qcew_crosswalk columns
COUNTY_CODE_COLUMN = "County Code"
MSA_CODE_COLUMN = "MSA Code"

# qcew columns
AREA_CODE_COLUMN = "area_fips"
INDUSTRY_CODE_COLUMN = "industry_code"
OWN_TITLE_COLUMN = "own_title"
YEAR_COLUMN = "year"
QUARTER_COLUMN = "qtr"
MONTH1_EMPLOYEE_LEVEL_COLUMN = "month1_emplvl"
MONTH2_EMPLOYEE_LEVEL_COLUMN = "month2_emplvl"
MONTH3_EMPLOYEE_LEVEL_COLUMN = "month3_emplvl"
INDUSTRY_TITLE_COLUMN = "industry_title"
QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN = "qtrly_estabs_count"
TOTAL_QUARTERLY_WAGES_COLUMN = "total_qtrly_wages"
TAXABLE_QUARTERLY_WAGES_COLUMN = "taxable_qtrly_wages"
QUARTERLY_CONTRIBUTIONS_COLUMN = "qtrly_contributions"
AVERAGE_WEEKLY_WAGE_COLUMN = "avg_wkly_wage"
LQ_MONTH1_EMPLOYEE_LEVEL_COLUMN = "lq_month1_emplvl"
LQ_MONTH2_EMPLOYEE_LEVEL_COLUMN = "lq_month2_emplvl"
LQ_MONTH3_EMPLOYEE_LEVEL_COLUMN = "lq_month3_emplvl"
LQ_QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN = "lq_qtrly_estabs_count"
LQ_TOTAL_QUARTERLY_WAGES_COLUMN = "lq_total_qtrly_wages"
LQ_TAXABLE_QUARTERLY_WAGES_COLUMN = "lq_taxable_qtrly_wages"
LQ_QUARTERLY_CONTRIBUTIONS_COLUMN = "lq_qtrly_contributions"
LQ_AVERAGE_WEEKLY_WAGE_COLUMN = "lq_avg_wkly_wage"

INITIAL_COLUMNS_OF_INTEREST_2025_AND_EARLIER = [
    AREA_CODE_COLUMN,
    INDUSTRY_CODE_COLUMN,
    OWN_TITLE_COLUMN,
    YEAR_COLUMN,
    QUARTER_COLUMN,
    MONTH1_EMPLOYEE_LEVEL_COLUMN,
    MONTH2_EMPLOYEE_LEVEL_COLUMN,
    MONTH3_EMPLOYEE_LEVEL_COLUMN,
    INDUSTRY_TITLE_COLUMN,
    QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN,
    TOTAL_QUARTERLY_WAGES_COLUMN,
    TAXABLE_QUARTERLY_WAGES_COLUMN,
    QUARTERLY_CONTRIBUTIONS_COLUMN,
    AVERAGE_WEEKLY_WAGE_COLUMN,
    LQ_MONTH1_EMPLOYEE_LEVEL_COLUMN,
    LQ_MONTH2_EMPLOYEE_LEVEL_COLUMN,
    LQ_MONTH3_EMPLOYEE_LEVEL_COLUMN,
    LQ_QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN,
    LQ_TOTAL_QUARTERLY_WAGES_COLUMN,
    LQ_TAXABLE_QUARTERLY_WAGES_COLUMN,
    LQ_QUARTERLY_CONTRIBUTIONS_COLUMN,
    LQ_AVERAGE_WEEKLY_WAGE_COLUMN
]

# Not deriving LQ data by MSA since I couldn't find a repeatable formula to do so (and I can't find an obvious formula to
# aggregate county-level LQ data to MSA-level).
INITIAL_COLUMNS_OF_INTEREST_2026_AND_LATER = [
    AREA_CODE_COLUMN,
    OWN_TITLE_COLUMN,
    INDUSTRY_CODE_COLUMN,
    YEAR_COLUMN,
    QUARTER_COLUMN,
    MONTH1_EMPLOYEE_LEVEL_COLUMN,
    MONTH2_EMPLOYEE_LEVEL_COLUMN,
    MONTH3_EMPLOYEE_LEVEL_COLUMN,
    INDUSTRY_TITLE_COLUMN,
    QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN,
    TOTAL_QUARTERLY_WAGES_COLUMN,
    TAXABLE_QUARTERLY_WAGES_COLUMN,
    QUARTERLY_CONTRIBUTIONS_COLUMN,
    AVERAGE_WEEKLY_WAGE_COLUMN,
]

# additional columns for final output
DATE_COLUMN = "date"

def parse_qcew(qcew_folder: str | Path, 
               qcew_crosswalk_path: str | Path,
               metro_mappings_path: str | Path,
               x13_folder: str) -> pd.DataFrame:
    
    msa_codes_of_interest, county_to_msa_dict = connect_qcew_crosswalk_with_metro_mappings(qcew_crosswalk_path = qcew_crosswalk_path,
                                                                                           metro_mappings_path = metro_mappings_path)

    list_of_industry_dataframes = []
    # Used Gemini Hydrogen 4.0 to find logic for iterating through subdirectories.
    for folder in qcew_folder.iterdir():
        # Ensuring that folder is indeed a directory.
        if folder.is_dir():
            for quarterly_folder in folder.iterdir():
                # This is the folder which contains all of the relevant industry files
                for industry_file in quarterly_folder.iterdir():
                    # Before even reading the file, it is necessary to evaluate whether the file contains an industry of interest.
                    # This is done by checking if one of the industries of interest is in the filename.
                    if not any(industry in industry_file.name for industry in INDUSTRIES_OF_INTEREST):
                        continue
                    industry_df = pd.read_csv(industry_file,
                                              dtype={
                                                    AREA_CODE_COLUMN: str,
                                                    "disclosure_code": str,
                                                    "lq_disclosure_code": str,
                                                    "oty_disclosure_code": str,
                                                    })
                    print(industry_file.name)
                    # print(industry_df.head())
                    # For files where the year is 2025 or earlier, the MSA-level data already exists.
                    # This means that no additional processing is necessary outside of subsetting for
                    # rows with MSA codes of interest.
                    industry_df_msa = industry_df[industry_df[AREA_CODE_COLUMN].isin(msa_codes_of_interest)]

                    # Subsetting to only keep columns of interest
                    industry_df_msa = industry_df_msa[INITIAL_COLUMNS_OF_INTEREST_2025_AND_EARLIER]

                    # Industry data after 2025 (meaning just 2026) only contains county-level data,
                    # so MSA-level data must be aggregated from county-level data.
                    if industry_df_msa.empty:
                        industry_df_county = industry_df[industry_df[AREA_CODE_COLUMN].isin(list(county_to_msa_dict.keys()))]
                        industry_df_county = industry_df_county[INITIAL_COLUMNS_OF_INTEREST_2026_AND_LATER]
                        
                        # Used Gemini Hydrogen 4.0 to find the map function to create a new column based on the dictionary key-value pairs.
                        # Also, the AREA_CODE_COLUMN is being replaced with MSA values.
                        temporary_county_code_column = "TEMPORARY_COUNTY_CODE"
                        industry_df_county.rename(columns={AREA_CODE_COLUMN: temporary_county_code_column}, inplace=True)
                        industry_df_county[AREA_CODE_COLUMN] = industry_df_county[temporary_county_code_column].map(county_to_msa_dict)

                        list_of_msa_dataframes = []
                        for msa_code in msa_codes_of_interest:
                            industry_df_county_msa_subset = industry_df_county[industry_df_county[AREA_CODE_COLUMN] == msa_code]

                            # It is necessary to iterate through each quarter in the dataframe to get quarterly MSA-level values.
                            unique_year_quarter_combinations = industry_df_county_msa_subset[[YEAR_COLUMN, QUARTER_COLUMN]].drop_duplicates().to_numpy().tolist()
                            for unique_year_quarter in unique_year_quarter_combinations:
                                year = unique_year_quarter[0]
                                quarter = unique_year_quarter[1]

                                msa_df_year_quarter_subset = industry_df_county_msa_subset[(industry_df_county_msa_subset[YEAR_COLUMN] == year) &
                                                                                (industry_df_county_msa_subset[QUARTER_COLUMN] == quarter)]
                                # Aggregating to MSA-level data from county-level data using the BLS guidelines below
                                # https://www.bls.gov/cew/publications/factsheets/aggregating-msa-microsa-and-csa-data-from-county-data.htm

                                # Calculating MSA-level values
                                # The total quarterly wages and employee level for the MSA is the sum of all county totals
                                msa_total_quarterly_wages = msa_df_year_quarter_subset[TOTAL_QUARTERLY_WAGES_COLUMN].sum()
                                msa_taxable_quarterly_wages = msa_df_year_quarter_subset[TAXABLE_QUARTERLY_WAGES_COLUMN].sum()
                                msa_total_quarterly_establishments = msa_df_year_quarter_subset[QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN].sum()
                                msa_quarterly_contributions = msa_df_year_quarter_subset[QUARTERLY_CONTRIBUTIONS_COLUMN].sum()
                                msa_month1_employee_level = msa_df_year_quarter_subset[MONTH1_EMPLOYEE_LEVEL_COLUMN].sum()
                                msa_month2_employee_level = msa_df_year_quarter_subset[MONTH2_EMPLOYEE_LEVEL_COLUMN].sum()
                                msa_month3_employee_level = msa_df_year_quarter_subset[MONTH3_EMPLOYEE_LEVEL_COLUMN].sum()
                                

                                # The average weekly wage is calculated using the same formula QCEW uses (I checked this against their real numbers)
                                # The final number is rounded to an integer because that is how the other average weekly totals are calculated in the original dataset.
                                msa_average_employee_level = (msa_month1_employee_level + msa_month2_employee_level + msa_month3_employee_level) / 3
                                number_of_weeks_in_a_quarter = 13
                                # Updated rounding methodology using Gemini Hydrogen 4.0
                                msa_average_weekly_wage = (
                                    round(msa_total_quarterly_wages / (msa_average_employee_level * number_of_weeks_in_a_quarter))
                                    if msa_average_employee_level > 0
                                    else 0
                                )

                                # Getting final values needed from the first row in the subset, as they are the same for all rows
                                industry_code = msa_df_year_quarter_subset[INDUSTRY_CODE_COLUMN].iloc[0]
                                industry_title = msa_df_year_quarter_subset[INDUSTRY_TITLE_COLUMN].iloc[0]

                                msa_year_quarter_df = pd.DataFrame(
                                    {
                                        AREA_CODE_COLUMN: msa_code,
                                        INDUSTRY_CODE_COLUMN: industry_code,
                                        YEAR_COLUMN: year,
                                        QUARTER_COLUMN: quarter,
                                        MONTH1_EMPLOYEE_LEVEL_COLUMN: msa_month1_employee_level,
                                        MONTH2_EMPLOYEE_LEVEL_COLUMN: msa_month2_employee_level,
                                        MONTH3_EMPLOYEE_LEVEL_COLUMN: msa_month3_employee_level,
                                        INDUSTRY_TITLE_COLUMN: industry_title,
                                        QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN: msa_total_quarterly_establishments,
                                        TOTAL_QUARTERLY_WAGES_COLUMN: msa_total_quarterly_wages,
                                        TAXABLE_QUARTERLY_WAGES_COLUMN: msa_taxable_quarterly_wages,
                                        QUARTERLY_CONTRIBUTIONS_COLUMN: msa_quarterly_contributions,
                                        AVERAGE_WEEKLY_WAGE_COLUMN: msa_average_weekly_wage,
                                    },
                                    index=[0] # Used because this is a one-row dataframe.
                                )

                                list_of_msa_dataframes.append(msa_year_quarter_df)
                        
                        # Now that all MSA-level rows are calculated and included in the list of msa dataframes, the new industry_df_msa can be concatenated
                        try:
                            industry_df_msa = pd.concat(list_of_msa_dataframes, ignore_index = True)
                        except ValueError as e:
                            # Some industry dataframes don't apply to the MSAs of interest, resulting in a list_of_msa_dataframes
                            # full of empty dataframes and a concatenation ValueError. The process should simply continue, skipping over this.
                            continue

                    # Regardless of the year, all dataframes should have a date column instead of year and quarter column.
                    # Used Gemini Hydrogen 4.0 to convert year and quarter combinations to datetime objects
                    industry_df_msa[DATE_COLUMN] = pd.to_datetime({
                        "year": industry_df_msa[YEAR_COLUMN],
                        "month": (industry_df_msa[QUARTER_COLUMN] - 1) * 3 + 1,
                        "day": 1,
                    })

                    # Dropping year and quarter columns as they are no longer needed
                    industry_df_msa.drop([YEAR_COLUMN, QUARTER_COLUMN], axis = 1, inplace = True)

                    # All necessary processing for the MSA-level industry dataframe is complete, meaning it is time to append to the overall list.
                    list_of_industry_dataframes.append(industry_df_msa)

    full_industry_dataframe = pd.concat(list_of_industry_dataframes, ignore_index = True)
    
    # Used Gemini Hydrogen 4.0 to remove NAICS DDDD from industry title so they are all of the same format.
    # Standardize industry_title by removing leading "NAICS", industry code digits/ranges, and extra whitespace
    full_industry_dataframe[INDUSTRY_TITLE_COLUMN] = (
        full_industry_dataframe[INDUSTRY_TITLE_COLUMN]
        .str.replace(r"^(?:NAICS\s+)?[\d-]+\s*", "", regex=True)
        .str.strip()
    )

    # Used Gemini Hydrogen 4.0 to remove trailing and leading zero values and also linearly interpolate missing values in the middle.
    def trim_and_interpolate_zeros_na(df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
        df = df.sort_values(DATE_COLUMN).reset_index(drop=True)
        cols_to_clean = [col for col in numeric_columns if col in df.columns]

        # Replacing 0 with NaN and setting limit_area="inside" keeps leading/trailing zeros as NaN
        # without dropping rows, while linearly interpolating interior 0/NaN runs of any length.
        df[cols_to_clean] = (
            df[cols_to_clean]
            .astype(float)
            .replace(0.0, float("nan"))
            .interpolate(method="linear", limit_area="inside")
        )
        return df

    list_of_interpolated_dataframes = []
    unique_msa_industry_code_combinations = full_industry_dataframe[[AREA_CODE_COLUMN, INDUSTRY_CODE_COLUMN]].drop_duplicates().to_numpy().tolist()
    for unique_msa_industry_code in unique_msa_industry_code_combinations:
        msa = unique_msa_industry_code[0]
        industry_code = unique_msa_industry_code[1]

        msa_industry_code_subset = full_industry_dataframe[(full_industry_dataframe[AREA_CODE_COLUMN] == msa) &
                                                           (full_industry_dataframe[INDUSTRY_CODE_COLUMN] == industry_code)]
        
        COLUMNS_TO_INTERPOLATE = [
            QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN,
            TOTAL_QUARTERLY_WAGES_COLUMN,
            TAXABLE_QUARTERLY_WAGES_COLUMN,
            QUARTERLY_CONTRIBUTIONS_COLUMN,
            AVERAGE_WEEKLY_WAGE_COLUMN,
        ]

        cleaned_subset = trim_and_interpolate_zeros_na(msa_industry_code_subset, COLUMNS_TO_INTERPOLATE)
        list_of_interpolated_dataframes.append(cleaned_subset)

    interpolated_industry_dataframe = pd.concat(list_of_interpolated_dataframes, ignore_index=True)

    # NAICS 10 Total All Industries contains more than just Private rows for OWN_TITLE, non-Private rows must be dropped.
    interpolated_industry_dataframe = interpolated_industry_dataframe[interpolated_industry_dataframe[OWN_TITLE_COLUMN] == "Private"]

    # Seasonally adjusted values weren't reliable, so seasonal adjustment won't be performed.

    # # It is necessary to subset by MSA, and industry code to seasonally adjust data (was not possible earlier since the data is stored in yearly folders)
    # list_of_seasonally_adjusted_dataframes = []
    # unique_msa_industry_code_combinations = full_industry_dataframe[[AREA_CODE_COLUMN, INDUSTRY_CODE_COLUMN]].drop_duplicates().to_numpy().tolist()
    # for unique_msa_industry_code in unique_msa_industry_code_combinations:
    #     msa = unique_msa_industry_code[0]
    #     industry_code = unique_msa_industry_code[1]

    #     msa_industry_code_subset = full_industry_dataframe[(full_industry_dataframe[AREA_CODE_COLUMN] == msa) &
    #                                                        (full_industry_dataframe[INDUSTRY_CODE_COLUMN] == industry_code)]
    #     try:
    #         seasonally_adjusted_msa_industry_code_subset = seasonally_adjust_series(df = msa_industry_code_subset,
    #                                                             columns_to_seasonally_adjust=[
    #                                                                 QUARTERLY_ESTABLISHMENTS_COUNT_COLUMN,
    #                                                                 TOTAL_QUARTERLY_WAGES_COLUMN,
    #                                                                 TAXABLE_QUARTERLY_WAGES_COLUMN,
    #                                                                 QUARTERLY_CONTRIBUTIONS_COLUMN,
    #                                                                 AVERAGE_WEEKLY_WAGE_COLUMN
    #                                                             ],
    #                                                             x13_folder = x13_folder,
    #                                                             date_col = DATE_COLUMN)
    #         list_of_seasonally_adjusted_dataframes.append(seasonally_adjusted_msa_industry_code_subset)
    #     except AttributeError as e:
    #         # There was inconsistency between dates/quarters for this MSA and industry code combination.
    #         # Skipping over this to continue seasonal adjustment for other series.
    #         list_of_seasonally_adjusted_dataframes.append(msa_industry_code_subset)
        

    # final_industry_dataframe = pd.concat(list_of_seasonally_adjusted_dataframes, ignore_index = True)

    return interpolated_industry_dataframe
