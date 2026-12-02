"""The purpose of this file is to parse the cilivian labor fore and unemployment by metropolitan area (seasonally adjusted) data."""

import pandas as pd
from pathlib import Path

from utility import convert_daily_monthly_to_quarterly

# New columns
DATE = "date"

# Labor and unemployment columns
LAUS_CODE = "LAUS Code"
AREA_FIPS_CODE = "Area FIPS Code"
ST_FIPS_CODE = "ST FIPS Code"
YEAR = "Year"
MONTH = "Month"
LABOR_FORCE = "Civilian Labor Force"
EMPLOYMENT = "Employment"
UNEMPLOYMENT = "Unemployment"
UNEMPLOYMENT_RATE = "Unemployment Rate"
SA_EXTENSION = "_sa"

# Metro mappings columns
AREA_FIPS_CODE_METRO_MAPPINGS = "area_fips_code"

# Labor and unemployment column renaming
LABOR_COLUMN_RENAME_DICT = {
    LAUS_CODE: "laus_code",
    AREA_FIPS_CODE: AREA_FIPS_CODE_METRO_MAPPINGS,
    ST_FIPS_CODE: "st_fips_code",
    LABOR_FORCE: "labor_force_avg",
    EMPLOYMENT: "employment_avg",
    UNEMPLOYMENT: "unemployment_avg",
    UNEMPLOYMENT_RATE: "unemployment_rate_avg"
}

def parse_labor_and_unemployment(labor_and_unemployment_path: str | Path,
                                 metro_mappings_path: str | Path) -> pd.DataFrame:
    # It is important to get all of the unique MSA codes that are relevant from the metro mappings.
    metro_mappings = pd.read_csv(metro_mappings_path, dtype={AREA_FIPS_CODE_METRO_MAPPINGS: str})
    msa_codes_of_interest = metro_mappings[AREA_FIPS_CODE_METRO_MAPPINGS].unique().tolist()

    # Used Gemini Hydrogen 4.0 to figure out how to set certain characters to na from the get-go
    labor_data = pd.read_excel(
        labor_and_unemployment_path,
        skiprows=2,               # Skips rows 1 and 2; row 3 becomes the header
        na_values=["(n)", # Replaces exact matches with NaN
                   "(x)"],
        dtype={AREA_FIPS_CODE: str}
    )

    labor_data_msa = labor_data[labor_data[AREA_FIPS_CODE].isin(msa_codes_of_interest)]

    # Regardless of the year, all dataframes should have a date column instead of year and quarter column.
    # Used Gemini Hydrogen 4.0 to convert year and quarter combinations to datetime objects
    labor_data_msa[DATE] = pd.to_datetime({
        "year": labor_data_msa[YEAR],
        "month": labor_data_msa[MONTH],
        "day": 1,
    })

    labor_data_msa.drop(columns = [YEAR, MONTH], inplace = True)

    list_of_quarterly_labor_dataframes = []
    for msa in msa_codes_of_interest:
        labor_data_msa_subset = labor_data_msa[labor_data_msa[AREA_FIPS_CODE] == msa]

        # It is necessary to convert the frequency from monthly to quarterly.
        labor_data_msa_subset_quarterly = convert_daily_monthly_to_quarterly(df = labor_data_msa_subset,
                                                                             aggregation_function = "mean",
                                                                             date_column_name = DATE,
                                                                             group_columns = [
                                                                                 LAUS_CODE,
                                                                                 AREA_FIPS_CODE
                                                                             ])
        
        # It is necessary to re-calculate the average unemployment rate because the new "quarterly" rates are incorrect.
        # This is because each original unemployment rate was only saved containing 1 decimal place, leading to some serious rounding issues.
        labor_data_msa_subset_quarterly[UNEMPLOYMENT_RATE] = labor_data_msa_subset_quarterly[UNEMPLOYMENT] / labor_data_msa_subset_quarterly[LABOR_FORCE]
        
        list_of_quarterly_labor_dataframes.append(labor_data_msa_subset_quarterly)

    # Returning final quarterly labor and unemployment dataset
    return pd.concat(list_of_quarterly_labor_dataframes, ignore_index = True).rename(columns = LABOR_COLUMN_RENAME_DICT)