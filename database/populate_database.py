"""The purpose of this file is to run all parsing functions and populate the sqlite3 database file with all of the relevant tables."""

import tomllib
import sys
import sqlite3
import time
import pandas as pd
from pathlib import Path

# Used Gemini Hydrogen 4.0 to resolve root directory issues related to calling utility functions within the parser scripts.
# Point to project_root/ (one level above database/)
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from parsers.parse_known_offenses import get_known_offenses_quarterly_df
from parsers.parse_airport_traffic import parse_airport_traffic
from parsers.parse_google_trends import parse_google_trends
from parsers.parse_national_park_visits import parse_national_park_visits
from parsers.parse_qcew import parse_qcew
from parsers.parse_bps_housing_permits import parse_bps_housing_permits
from parsers.parse_labor_and_unemployment import parse_labor_and_unemployment
from parsers.parse_electricity_sales import parse_electricity_sales
from parsers.parse_natural_gas_consumption import parse_natural_gas_consumption
from parsers.parse_nahb_national import parse_nahb_national
from parsers.parse_nahb_regional import parse_nahb_regional
from parsers.parse_state_quarterly_gdp import parse_state_quarterly_gdp
from parsers.parse_irpd import parse_implicit_regional_price_deflator
from parsers.parse_rpp import parse_regional_price_parities
from parsers.parse_pce import parse_state_personal_consumption_expenditures
from parsers.parse_traffic_congestion import parse_traffic_congestion
from parsers.parse_state_taxes import parse_state_taxes
from parsers.parse_fred_series import parse_fred_series
from parsers.parse_enrollment import parse_enrollment
from parsers.parse_zhvi import parse_zhvi
from parsers.parse_acs_s1901 import parse_acs_s1901
from parsers.parse_current_state_tax_brackets import parse_current_state_tax_brackets

# Initial dictionary keys
API_KEYS = "API_KEYS"
DATA_FOLDERS = "DATA_FOLDERS"
DATA_PATHS = "DATA_PATHS"
DATA_INFO = "DATA_INFO"
DATABASE = "DATABASE"

# Specific dictionary keys (after initial)
FRED = "FRED"
CENSUS_REGION_SERIES_PATH = "census_region_series_path"
ENROLLMENT_PATH = "enrollment_path"
NATIONAL_SERIES_PATH = "national_series_path"
STATE_SERIES_PATH = "state_series_path"

CONDO_HOME_PATH  = "condo_home_path"
SINGLE_FAMILY_HOME_PATH = "single_family_home_path"
SINGLE_FAMILY_RENTAL_PATH = "single_family_rental_path"
MULTI_FAMILY_RENTAL_PATH = "multi_family_rental_path"

KNOWN_OFFENSES_QUARTERLY_FOLDER = "known_offenses_quarterly_folder"
KNOWN_OFFENSES_SUMMARY_PATH = "known_offenses_summary_path"
AIRPORT_TRAFFIC_FOLDER = "airport_traffic_folder"
GOOGLE_TRENDS_FOLDER = "google_trends_folder"
NATIONAL_PARK_VISITS_FOLDER = "national_park_recreational_visits_folder"
QCEW_FOLDER = "qcew_industry_folder"
QCEW_CROSSWALK_PATH = "qcew_county_msa_crosswalk_path"
METRO_MAPPINGS_PATH = "metropolitan_area_mappings_path"
BPS_HOUSING_PERMITS_PATH = "bps_housing_permits_path"
LABOR_AND_UNEMPLOYMENT_PATH = "labor_and_unemployment_path"
ELECTRICITY_SALES_PATH = "electricity_sales_path"
NATURAL_GAS_CONSUMPTION_PATH = "natural_gas_consumption_path"
NAHB_NATIONAL_PATH = "nahb_national_components_path"
NAHB_REGIONAL_PATH = "nahb_regional_hmi_path"
STATE_QUARTERLY_GDP_PATH = "state_quarterly_gdp_path"
IMPLICIT_REGIONAL_PRICE_DEFLATOR_PATH = "implicit_regional_price_deflator_path"
REGIONAL_PRICE_PARITIES_BY_MSA_PATH = "regional_price_parities_by_msa_path"
STATE_PERSONAL_CONSUMPTION_EXPENDITURES_PATH = "state_personal_consumption_expenditures_path"
TRAFFIC_CONGESTION_PATH = "traffic_congestion_path"
STATE_TAX_PATH = "state_tax_path"
DATABASE_PATH = "database_path"

ACS_S1901_PATH = "acs_s1901_path"
CURRENT_STATE_TAX_BRACKETS_PATH = "current_state_tax_brackets_path"

# It is necessary to keep track of the relative location of config so it can be applied to all of the file names stored in config.
CONFIG_RELATIVE_LOCATION = "../"
CONFIG_FILENAME = "config_template.toml"
config_path = Path(CONFIG_RELATIVE_LOCATION + CONFIG_FILENAME)
config = tomllib.loads(config_path.read_text(encoding="utf-8"))
def make_config_path_relative(config_path: str) -> Path:
    return Path(CONFIG_RELATIVE_LOCATION + config_path)

census_region_series_path = make_config_path_relative(config[DATA_INFO][CENSUS_REGION_SERIES_PATH])
enrollment_path = make_config_path_relative(config[DATA_INFO][ENROLLMENT_PATH])
national_series_path = make_config_path_relative(config[DATA_INFO][NATIONAL_SERIES_PATH])
state_series_path = make_config_path_relative(config[DATA_INFO][STATE_SERIES_PATH])

condo_home_path = make_config_path_relative(config[DATA_PATHS][CONDO_HOME_PATH])
single_family_home_path = make_config_path_relative(config[DATA_PATHS][SINGLE_FAMILY_HOME_PATH])
single_family_rental_path = make_config_path_relative(config[DATA_PATHS][SINGLE_FAMILY_RENTAL_PATH])
multi_family_rental_path = make_config_path_relative(config[DATA_PATHS][MULTI_FAMILY_RENTAL_PATH])

known_offenses_quarterly_folder = make_config_path_relative(config[DATA_FOLDERS][KNOWN_OFFENSES_QUARTERLY_FOLDER])
known_offenses_summary_path = make_config_path_relative(config[DATA_PATHS][KNOWN_OFFENSES_SUMMARY_PATH])
airport_traffic_folder = make_config_path_relative(config[DATA_FOLDERS][AIRPORT_TRAFFIC_FOLDER])
google_trends_folder = make_config_path_relative(config[DATA_FOLDERS][GOOGLE_TRENDS_FOLDER])
national_park_recreational_visits_folder = make_config_path_relative(config[DATA_FOLDERS][NATIONAL_PARK_VISITS_FOLDER])
qcew_folder = make_config_path_relative(config[DATA_FOLDERS][QCEW_FOLDER])
qcew_crosswalk_path = make_config_path_relative(config[DATA_INFO][QCEW_CROSSWALK_PATH])
metro_mappings_path = make_config_path_relative(config[DATA_INFO][METRO_MAPPINGS_PATH])
bps_housing_permits_path = make_config_path_relative(config[DATA_PATHS][BPS_HOUSING_PERMITS_PATH])
labor_and_unemployment_path = make_config_path_relative(config[DATA_PATHS][LABOR_AND_UNEMPLOYMENT_PATH])
electricity_sales_path = make_config_path_relative(config[DATA_PATHS][ELECTRICITY_SALES_PATH])
natural_gas_consumption_path = make_config_path_relative(config[DATA_PATHS][NATURAL_GAS_CONSUMPTION_PATH])
nahb_national_path = make_config_path_relative(config[DATA_PATHS][NAHB_NATIONAL_PATH])
nahb_regional_path = make_config_path_relative(config[DATA_PATHS][NAHB_REGIONAL_PATH])
state_quarterly_gdp_path = make_config_path_relative(config[DATA_PATHS][STATE_QUARTERLY_GDP_PATH])
implicit_regional_price_deflator_path = make_config_path_relative(config[DATA_PATHS][IMPLICIT_REGIONAL_PRICE_DEFLATOR_PATH])
regional_price_parities_by_msa_path = make_config_path_relative(config[DATA_PATHS][REGIONAL_PRICE_PARITIES_BY_MSA_PATH])
state_personal_consumption_expenditures_path = make_config_path_relative(config[DATA_PATHS][STATE_PERSONAL_CONSUMPTION_EXPENDITURES_PATH])
traffic_congestion_path = make_config_path_relative(config[DATA_PATHS][TRAFFIC_CONGESTION_PATH])
state_tax_path = make_config_path_relative(config[DATA_PATHS][STATE_TAX_PATH])

database_path = make_config_path_relative(config[DATABASE][DATABASE_PATH])
fred_api_key = config[API_KEYS][FRED]

acs_s1901_path = make_config_path_relative(config[DATA_PATHS][ACS_S1901_PATH])
current_state_tax_brackets_path = make_config_path_relative(config[DATA_PATHS][CURRENT_STATE_TAX_BRACKETS_PATH])

x13_folder = str(make_config_path_relative(config["X13"]["x13_folder"])) # Needs to be a str because that is what statsmodels expects

known_offenses_df = get_known_offenses_quarterly_df(known_offenses_summary_path = known_offenses_summary_path,
    known_offenses_quarterly_folder = known_offenses_quarterly_folder,
    x13_folder = x13_folder)

airport_traffic_df = parse_airport_traffic(airport_traffic_folder = airport_traffic_folder)

google_trends_df = parse_google_trends(google_trends_folder = google_trends_folder,
                                       x13_folder = x13_folder)

national_park_df = parse_national_park_visits(national_park_recreational_visits_folder = national_park_recreational_visits_folder,
    x13_folder = x13_folder)

qcew_df = parse_qcew(qcew_folder = qcew_folder,
    qcew_crosswalk_path = qcew_crosswalk_path,
    metro_mappings_path = metro_mappings_path,
    x13_folder = x13_folder)

start_time = time.time()
print("Starting parsing of BPS housing permits")
bps_housing_permits_df = parse_bps_housing_permits(bps_housing_permits_path = bps_housing_permits_path,
    qcew_crosswalk_path = qcew_crosswalk_path,
    metro_mappings_path = metro_mappings_path,
    x13_folder = x13_folder)
print(f"Finished parsing BPS housing permits after {(time.time() - start_time) / 60} minutes.")

labor_and_unemployment_df = parse_labor_and_unemployment(labor_and_unemployment_path = labor_and_unemployment_path,
    metro_mappings_path = metro_mappings_path)

electricity_sales_df = parse_electricity_sales(electricity_sales_path = electricity_sales_path,
    x13_folder = x13_folder)

print("Starting parsing of natural gas consumption")
start_time = time.time()
natural_gas_consumption_df = parse_natural_gas_consumption(natural_gas_consumption_path = natural_gas_consumption_path,
    x13_folder = x13_folder)
print(f"Finished parsing natural gas consumption after {(time.time() - start_time) / 60} minutes.")

nahb_national_df = parse_nahb_national(nahb_national_path)
nahb_regional_df = parse_nahb_regional(nahb_regional_path)

state_quarterly_gdp_df = parse_state_quarterly_gdp(state_quarterly_gdp_path = state_quarterly_gdp_path,
    x13_folder = x13_folder)

irpd_df = parse_implicit_regional_price_deflator(implicit_regional_price_deflator_path = implicit_regional_price_deflator_path)

rpp_df = parse_regional_price_parities(regional_price_parities_by_msa_path = regional_price_parities_by_msa_path)

pce_df = parse_state_personal_consumption_expenditures(state_personal_consumption_expenditures_path = state_personal_consumption_expenditures_path)

state_tax_df = parse_state_taxes(state_tax_path = state_tax_path)

enrollment_df = parse_enrollment(enrollment_path = enrollment_path)

# It is necessary to extract all FRED codes from the metropolitan areas, census region, state, and national tables.
fred_series_codes_set = set()
metro_mappings_df = pd.read_csv(metro_mappings_path, dtype={"area_fips_code": str,
                                                            "st_fips_code": str,
                                                            "region_id": str})
metro_mapping_fred_code_column_list = [
    "private_housing_units_permit_code_sa_fred",
    "population_fred",
    "consumer_price_index_all_items_fred"
]
for fred_code_column in metro_mapping_fred_code_column_list:
    fred_codes_of_interest = metro_mappings_df[fred_code_column].unique().tolist()
    fred_series_codes_set.update(fred_codes_of_interest)

traffic_congestion_df = parse_traffic_congestion(traffic_congestion_path = traffic_congestion_path)

urban_areas_of_interest = metro_mappings_df["traffic_congestion_urban_area"].unique().tolist()

traffic_congestion_df = traffic_congestion_df[traffic_congestion_df["urban_area"].isin(urban_areas_of_interest)]

census_region_series_df = pd.read_csv(census_region_series_path)
census_region_fred_code_column_list = [
    "rental_vacancy_rate_fred",
    "homeowner_vacancy_rate_fred",
    "homeownership_rate_fred"
]
for fred_code_column in census_region_fred_code_column_list:
    fred_codes_of_interest = census_region_series_df[fred_code_column].unique().tolist()
    fred_series_codes_set.update(fred_codes_of_interest)

state_series_df = pd.read_csv(state_series_path)
state_fred_code_column_list = [
    "rental_vacancy_rate_fred",
    "home_vacancy_rate_fred",
    "homeownership_rate_fred"
]
for fred_code_column in state_fred_code_column_list:
    fred_codes_of_interest = state_series_df[fred_code_column].unique().tolist()
    fred_series_codes_set.update(fred_codes_of_interest)

national_series_df = pd.read_csv(national_series_path)
national_fred_code_list = national_series_df["fred_code"].unique().tolist()
fred_series_codes_set.update(national_fred_code_list)

# # Using list comprehension logic from Gemini Hydrogen 4.0 to convert the set to list
# # and remove any NA values as well.
unique_fred_code_list = [fred_code for fred_code in fred_series_codes_set if not pd.isna(fred_code)]

fred_series_df, fred_info_df = parse_fred_series(unique_fred_code_list, api_key = fred_api_key)

# It is also necessary to extract all relevant region_id values from metropolitan areas to ensure that only
# relevant ZHVI rows are kept.
region_id_list = metro_mappings_df["region_id"].unique().tolist()

zhvi_df = parse_zhvi(
    condo_home_path = condo_home_path,
    single_family_home_path = single_family_home_path,
    single_family_rental_path = single_family_rental_path,
    multi_family_rental_path = multi_family_rental_path,
    region_id_list = region_id_list,
    x13_folder = x13_folder
)

acs_s1901_df, acs_s1901_metadata_df = parse_acs_s1901(acs_s1901_path=acs_s1901_path)

(
    state_income_tax_brackets_df,
    state_income_tax_deductions_df,
    federal_income_tax_brackets_df,
    federal_standard_deductions_df,
) = parse_current_state_tax_brackets(
    current_state_tax_brackets_path=current_state_tax_brackets_path
)

# Used Gemini Hydrogen 4.0 for dataframe sql table logic.
dataframes = {
    "known_offenses": known_offenses_df,
    "airport_traffic": airport_traffic_df,
    "google_trends": google_trends_df,
    "national_park_visits": national_park_df,
    "qcew": qcew_df,
    "bps_housing_permits": bps_housing_permits_df,
    "labor_unemployment": labor_and_unemployment_df,
    "electricity_sales": electricity_sales_df,
    "natural_gas_consumption": natural_gas_consumption_df,
    "nahb_national": nahb_national_df,
    "nahb_regional": nahb_regional_df,
    "state_gdp": state_quarterly_gdp_df,
    "irpd": irpd_df,
    "rpp": rpp_df,
    "pce": pce_df,
    "traffic_congestion": traffic_congestion_df,
    "state_taxes": state_tax_df,
    "fred_data": fred_series_df,
    "fred_info": fred_info_df,
    "enrollment": enrollment_df,
    "metro_mappings": metro_mappings_df,
    "state_mappings": state_series_df,
    "census_region_mappings": census_region_series_df,
    "national_mappings": national_series_df,
    "zhvi": zhvi_df,
    "acs_s1901": acs_s1901_df,
    "acs_s1901_metadata": acs_s1901_metadata_df,
    "state_income_tax_brackets": state_income_tax_brackets_df,
    "state_income_tax_deductions": state_income_tax_deductions_df,
    "federal_income_tax_brackets": federal_income_tax_brackets_df,
    "federal_standard_deductions": federal_standard_deductions_df
}

# Connect to (or create) the SQLite database
with sqlite3.connect(database_path) as conn:
    for table_name, df in dataframes.items():
        df.to_sql(
            name=table_name,
            con=conn,
            if_exists="replace", # Options: 'fail', 'replace', 'append'
            index=False, # Prevents writing the DataFrame index as a column
        )