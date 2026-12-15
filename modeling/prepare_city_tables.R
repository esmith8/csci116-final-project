#######################################################################################
# The purpose of this file is to integrate the information from all of the housing
# data tables on a per-city basis and store the integrated data in a separate database.
# These tables are used for modeling/forecasting purposes.
#######################################################################################

library(RcppTOML)
library(DBI)
library(RSQLite)
library(dplyr)
library(tidyr)
library(glue)
library(lubridate)

# Used Gemini Hydrogen 4.0 to set the working directory to the location of this file.
setwd(dirname(this.path::this.dir()))
config = parseTOML("config_template.toml")
database_path = config$DATABASE$database_path
city_database_path = config$DATABASE$city_database_path

# Establishing SQLite database connection
con = dbConnect(RSQLite::SQLite(), dbname = database_path)
city_con = dbConnect(RSQLite::SQLite(), dbname = city_database_path)

# Ensures that the connection closes automatically
on.exit(dbDisconnect(con), add = TRUE)
on.exit(dbDisconnect(city_con), add = TRUE)

# Reading all tables into a named list of dataframes
tables = dbListTables(con)
all_tables = setNames(
  lapply(tables, function(tbl) dbReadTable(con, tbl)),
  tables
)

metro_mappings = all_tables[["metro_mappings"]]
airport_traffic = all_tables[["airport_traffic"]]
bps_housing_permits = all_tables[["bps_housing_permits"]]
census_region_mappings = all_tables[["census_region_mappings"]]
electricity_sales = all_tables[["electricity_sales"]]
enrollment = all_tables[["enrollment"]]
fred_data = all_tables[["fred_data"]]
fred_info = all_tables[["fred_info"]]
google_trends = all_tables[["google_trends"]]
irpd = all_tables[["irpd"]]
known_offenses = all_tables[["known_offenses"]]
labor_unemployment = all_tables[["labor_unemployment"]]
nahb_national = all_tables[["nahb_national"]]
nahb_regional = all_tables[["nahb_regional"]]
national_mappings = all_tables[["national_mappings"]]
national_park_visits = all_tables[["national_park_visits"]]
natural_gas_consumption = all_tables[["natural_gas_consumption"]]
pce = all_tables[["pce"]]
qcew = all_tables[["qcew"]]
rpp = all_tables[["rpp"]]
state_gdp = all_tables[["state_gdp"]]
state_mappings = all_tables[["state_mappings"]]
state_taxes = all_tables[["state_taxes"]]
traffic_congestion = all_tables[["traffic_congestion"]]
zhvi = all_tables[["zhvi"]]

#######################################################################################
# Creating wide fred dataframe for easier data connection
#######################################################################################

# Found unique function through Gemini Hydrogen 4.0
national_fred_codes = unique(national_mappings$fred_code)

# Used Bing AI Overview to create a column renaming function
rename_column = function(df, old_column_name, new_column_name){
  names(df)[names(df) == old_column_name] = new_column_name
  return(df)
}

get_fred_series = function(series_code){
  # Used Gemini Hydrogen 4.0 to figure out the correct way to subset fred_data to only keep the columns of interest
  out = fred_data[fred_data$series_code == series_code, c("date", "value"), drop = FALSE]
  out = rename_column(out, "value", series_code)
  return(out)
}

# Used Gemini Hydrogen 4.0 to outer merge all national FRED series into one dataframe
# 1. Create a list of individual series data frames
national_series_list = lapply(national_fred_codes, get_fred_series)

# 2. Outer merge all data frames on "date"
national_df = Reduce(
  function(x, y) merge(x, y, by = "date", all = TRUE),
  national_series_list
)

# 3. Sort chronologically and reset row names
national_df = national_df[order(national_df$date), ]
rownames(national_df) = NULL
national_df

#######################################################################################
# Converting NAHB National data to wide format.
#######################################################################################

subset_nahb_national = function(df_list, component){
  nahb_national_subset = nahb_national[nahb_national$component == component, c("date", "value")]
  component_clean = gsub("-", "_", component)
  component_clean = gsub(":", "", tolower(component_clean))
  component_clean = gsub(" ", "_", component_clean)
  nahb_national_subset = rename_column(nahb_national_subset, "value", paste0("nahb_national_", component_clean))
  df_list = append_item_to_list(df_list, nahb_national_subset)
  return(df_list)
}

nahb_national_components = unique(nahb_national$component)

#######################################################################################
# Populating individual city tables
#######################################################################################

# Used Gemini Hydrogen 4.0 to get logic for appending an item to the end of a list, made it a function for reusability.
append_item_to_list = function(current_list, item){
  current_list[[length(current_list) + 1]] = item
  return (current_list)
}

create_msa_dataframe = function(row){
  df_list = list() # Will contain all dataframes to be outer merged at the end
  
  #######################################################################################
  # City-based row constants of interest
  #######################################################################################
  city = row$city
  state = row$state
  state_full = row$state_full
  region_id = row$region_id
  traffic_congestion_urban_area = row$traffic_congestion_urban_area
  national_park1 = row$national_park1
  national_park2 = row$national_park2
  national_park3 = row$national_park3
  national_park4 = row$national_park4
  private_housing_units_permit_code_sa_fred = row$private_housing_units_permit_code_sa_fred
  college = row$college1
  airport_code1 = row$airport_code1
  airport_code2 = row$airport_code2
  population_fred_code = row$population_fred
  area_fips_code = row$area_fips_code
  qcew_msa_code = row$qcew_msa_code
  cpi_fred_code = row$consumer_price_index_all_items_fred
  tourism_website = row$tourism_website
  
  #######################################################################################
  # ZHVI
  #######################################################################################
  subset_zhvi = function(df_list, zhvi_type){
    zhvi_subset = zhvi[(zhvi$region_id == region_id) &
                       (zhvi$type == zhvi_type), ]
    price = if (!all(is.na(zhvi_subset$price_sa))) "price_sa" else "price"
    zhvi_subset = zhvi_subset[, c("date", price), drop = FALSE]
    rownames(zhvi_subset) = NULL
    
    zhvi_type_clean = gsub(" ", "_", tolower(zhvi_type)) # Cleaning logic generated using Gemini Hydrogen 4.0
    zhvi_type_clean = gsub("/", "_", zhvi_type_clean)
    zhvi_type_clean = gsub("-", "_", zhvi_type_clean)
    zhvi_subset = rename_column(zhvi_subset, price, paste0(zhvi_type_clean, "_price"))
    df_list = append_item_to_list(df_list, zhvi_subset)
    return(df_list)
  }
  zhvi_types = unique(zhvi$type)
  for (zhvi_type in zhvi_types){
    df_list = subset_zhvi(df_list, zhvi_type)
  }
  
  #######################################################################################
  # Adding national data to list
  #######################################################################################
  df_list = append_item_to_list(df_list, national_df)
  
  for (component in nahb_national_components){
    df_list = subset_nahb_national(df_list, component)
  }
  
  #######################################################################################
  # State level connections (state_mappings)
  #######################################################################################
  state_mapping_row = state_mappings[state_mappings$state == state, ]
  state_rental_vacancy_rate_fred_code = state_mapping_row$rental_vacancy_rate_fred
  state_home_vacancy_rate_fred_code = state_mapping_row$home_vacancy_rate_fred
  state_homeownership_rate_fred_code = state_mapping_row$homeownership_rate_fred
  # State-level dataframes
  state_rental_vacancy_rate_df = get_fred_series(state_rental_vacancy_rate_fred_code)
  state_home_vacancy_rate_df = get_fred_series(state_home_vacancy_rate_fred_code)
  state_homeownership_rate_df = get_fred_series(state_homeownership_rate_fred_code)
  df_list = append_item_to_list(df_list, state_rental_vacancy_rate_df)
  df_list = append_item_to_list(df_list, state_home_vacancy_rate_df)
  df_list = append_item_to_list(df_list, state_homeownership_rate_df)
  
  #######################################################################################
  # Airport Traffic
  #######################################################################################
  # Used Gemini Hydrogen 4.0 to ensure airport numbers are summed for when there are two airport codes.  
  # Collect all non-NA airport codes (handles 0, 1, or 2 airports cleanly)
  valid_airports = unique(na.omit(c(airport_code1, airport_code2)))
  
  if (length(valid_airports) > 0) {
    airport_traffic_subset = airport_traffic[
      airport_traffic$airport_code %in% valid_airports,
      c("date", "traffic_type", "traffic_annual_rate")
    ]
    
    if (nrow(airport_traffic_subset) > 0) {
      # 1. Convert traffic_type to lowercase and replace spaces with underscores
      airport_traffic_subset$traffic_type = gsub(" ", "_", tolower(airport_traffic_subset$traffic_type))
      
      # 2. Sum values across airports for matching date and traffic_type
      # (Preserves NA instead of returning 0 if all airports are NA on a given date)
      safe_sum = function(x) if (all(is.na(x))) NA_real_ else sum(x, na.rm = TRUE)
      
      airport_traffic_summed = aggregate(
        traffic_annual_rate ~ date + traffic_type,
        data = airport_traffic_subset,
        FUN = safe_sum,
        na.action = na.pass
      )
      
      # 3. Pivot from long to wide
      airport_traffic_wide = reshape(
        airport_traffic_summed,
        idvar = "date",
        timevar = "traffic_type",
        direction = "wide"
      )
      
      # 4. Rename "traffic_annual_rate.<type>" to "<type>_airport_traffic_annual_rate"
      names(airport_traffic_wide) = sub(
        "^traffic_annual_rate\\.(.*)$",
        "\\1_airport_traffic_annual_rate",
        names(airport_traffic_wide)
      )
      rownames(airport_traffic_wide) = NULL
      
      df_list = append_item_to_list(df_list, airport_traffic_wide)
    }
  }
  
  #######################################################################################
  # BPS Housing Permits
  #######################################################################################
  # We are primarily interested in the Units for Buildings 1 and 5+, seasonally adjusted if possible but original when necessary
  # Used Gemini Hydrogen 4.0 to prefer _sa when possible but use the regular as a backup
  # 1. Filter rows for the MSA (using which() safely ignores NA MSA_CODEs)
  idx = which(bps_housing_permits$MSA_CODE == qcew_msa_code)
  bps_sub = bps_housing_permits[idx, , drop = FALSE]
  
  # 2. Choose _sa columns if they are not all NA; otherwise fall back to original columns
  col_1_unit = if (!all(is.na(bps_sub$UNITS_1_UNIT_sa))) "UNITS_1_UNIT_sa" else "UNITS_1_UNIT"
  col_5_units = if (!all(is.na(bps_sub$UNITS_5_UNITS_sa))) "UNITS_5_UNITS_sa" else "UNITS_5_UNITS"
  
  # 3. Subset date and the selected columns
  bps_housing_permits_subset = bps_sub[, c("date", col_1_unit, col_5_units), drop = FALSE]
  rownames(bps_housing_permits_subset) = NULL
  
  df_list = append_item_to_list(df_list, bps_housing_permits_subset)
  
  #######################################################################################
  # State Electricity Sales
  #######################################################################################
  # Used Gemini Hydrogen 4.0 to implement the following logic:
  # For each sector, prioritize the _sa versions of price, revenue, and sales, otherwise use the default versions.
  target_sectors <- c("all sectors", "commercial", "industrial", "residential")
  metrics <- c("price", "revenue", "sales")
  
  idx <- which(
    electricity_sales$state == state &
      tolower(electricity_sales$sector) %in% target_sectors
  )
  electricity_sales_sub <- electricity_sales[idx, , drop = FALSE]
  
  sector_dfs <- list()
  
  for (sec in target_sectors) {
    sec_df <- electricity_sales_sub[tolower(electricity_sales_sub$sector) == sec, , drop = FALSE]
    
    if (nrow(sec_df) > 0) {
      # 1. For each metric, pick the _sa column if not all NA; otherwise fall back to non-_sa
      selected_cols <- vapply(metrics, function(m) {
        sa_col <- paste0(m, "_sa")
        if (!all(is.na(sec_df[[sa_col]]))) sa_col else m
      }, character(1))
      
      # 2. Subset to date and the chosen columns
      out <- sec_df[, c("date", selected_cols), drop = FALSE]
      
      # 3. Append "_<sector>" (with spaces replaced by "_") to each variable name
      sec_suffix <- gsub(" ", "_", sec)
      names(out)[-1] <- paste0("electricity_", selected_cols, "_", sec_suffix)
      
      sector_dfs[[length(sector_dfs) + 1]] <- out
    }
  }
  
  # 4. Outer merge all sector dataframes on "date"
  if (length(sector_dfs) > 0) {
    electricity_sales_wide <- Reduce(
      function(x, y) merge(x, y, by = "date", all = TRUE),
      sector_dfs
    )
    electricity_sales_wide <- electricity_sales_wide[order(electricity_sales_wide$date), ]
    rownames(electricity_sales_wide) <- NULL
  }
  
  df_list = append_item_to_list(df_list, electricity_sales_wide)
  
  #######################################################################################
  # Enrollment
  #######################################################################################
  if (!is.na(college)){
    enrollment_subset = enrollment[enrollment$institution == college, c("date", "enrollment")]
    df_list = append_item_to_list(df_list, enrollment_subset)
  }
  
  #######################################################################################
  # Google Trends
  #######################################################################################
  google_trends_subset = google_trends[(google_trends$city == city) & 
                                         (google_trends$state == state), ]
  relative_interest = if (!all(is.na(google_trends_subset$relative_interest_sa))) "relative_interest_sa" else "relative_interest"
  
  google_trends_subset = google_trends_subset[, c("date", relative_interest), drop = FALSE]
  rownames(google_trends_subset) = NULL
  
  df_list = append_item_to_list(df_list, google_trends_subset)
  
  #######################################################################################
  # IRPD (Implicit Regional Price Deflator)
  #######################################################################################
  irpd_subset = irpd[irpd$msa_code == area_fips_code, c("date", "value")]
  irpd_subset = rename_column(irpd_subset, "value", "irpd")
  
  df_list = append_item_to_list(df_list, irpd_subset)
  
  #######################################################################################
  # Known Offenses (Total, Violent, and Property Crime)
  #######################################################################################
  # Miami is the only city which should not use known offense data, as most crime data for Miami was discarded as it was inconsistent.
  city_lower = tolower(city)
  state_lower = tolower(state)
  if (city_lower != "miami"){
    known_offenses_subset = known_offenses[(known_offenses$city == city_lower) &
                                             (known_offenses$state == state_lower), ]
    total_crime = if (!all(is.na(known_offenses_subset$total_crime_sa))) "total_crime_sa" else "total_crime"
    total_property_crime = if (!all(is.na(known_offenses_subset$total_property_crime))) "total_property_crime_sa" else "total_property_crime"
    total_violent_crime = if (!all(is.na(known_offenses_subset$total_violent_crime_sa))) "total_violent_crime_sa" else "total_violent_crime"
    known_offenses_subset = known_offenses_subset[, c("date", total_crime, total_property_crime, total_violent_crime), drop = FALSE]
    rownames(known_offenses_subset) = NULL
    
    df_list = append_item_to_list(df_list, known_offenses_subset)
  }
  
  #######################################################################################
  # Labor and Unemployment
  #######################################################################################
  # Unemployment rate is the only variable of interest here
  unemployment_rate = labor_unemployment[labor_unemployment$area_fips_code == area_fips_code, c("date", "unemployment_rate_avg")]
  df_list = append_item_to_list(df_list, unemployment_rate)
  
  #######################################################################################
  # NAHB HMI Regional
  #######################################################################################
  census_region = state_mapping_row$census_region
  regional_hmi = nahb_regional[nahb_regional$region == census_region, c("date", "hmi")]
  df_list = append_item_to_list(df_list, regional_hmi)
  
  #######################################################################################
  # National Park Visits
  #######################################################################################
  subset_national_park = function(df_list, national_park_name){
    national_park_visits_subset = national_park_visits[national_park_visits$park_name == national_park_name, c("date",
                                                                                                               "total_visits_sa")]
    national_park_name_clean = gsub(" ", "_", tolower(national_park_name)) # Cleaning logic generated using Gemini Hydrogen 4.0
    national_park_visits_subset = rename_column(national_park_visits_subset, "total_visits_sa", paste0(national_park_name_clean, "_total_visits_sa"))
    df_list = append_item_to_list(df_list, national_park_visits_subset)
    return(df_list)
  }
  valid_parks = unique(na.omit(c(national_park1, national_park2, national_park3, national_park4)))
  for (national_park_name in valid_parks){
    df_list = subset_national_park(df_list, national_park_name)
  }
  
  #######################################################################################
  # Natural Gas Consumption
  #######################################################################################
  subset_natural_gas = function(df_list, process_name){
    natural_gas_subset = natural_gas_consumption[(natural_gas_consumption$process_name == process_name) &
                                                   (natural_gas_consumption$state == state), ]
    value = if (!all(is.na(natural_gas_subset$value_sa))) "value_sa" else "value"
    natural_gas_subset = natural_gas_subset[, c("date", value), drop = FALSE]
    rownames(natural_gas_subset) = NULL
    
    process_name_clean = gsub(" ", "_", tolower(process_name)) # Cleaning logic generated using Gemini Hydrogen 4.0
    natural_gas_subset = rename_column(natural_gas_subset, value, paste0(process_name_clean, "_", value))
    df_list = append_item_to_list(df_list, natural_gas_subset)
    return(df_list)
  }
  natural_gas_process_name = c("Commercial Consumption", "Industrial Consumption", "Residential Consumption")
  for (process_name in natural_gas_process_name){
    df_list = subset_natural_gas(df_list, process_name)
  }
  
  #######################################################################################
  # Personal Consumption Expenditures
  #######################################################################################
  subset_pce = function(df_list, pce_description){
    pce_subset = pce[(pce$state_full == state_full) &
                       (pce$description == pce_description), c("date", "value")]
    pce_description_name_clean = gsub(" ", "_", tolower(pce_description))
    # Removing additional special characters
    pce_description_name_clean = gsub("[:()]", "", pce_description_name_clean)
    
    pce_subset = rename_column(pce_subset, "value", paste0("pce_", pce_description_name_clean))
    
    df_list = append_item_to_list(df_list, pce_subset)
    return(df_list)
  }
  
  pce_descriptions = unique(na.omit(pce$description))
  for (pce_description in pce_descriptions){
    df_list = subset_pce(df_list, pce_description)
  }
  
  #######################################################################################
  # Population and CPI
  #######################################################################################
  if (!is.na(population_fred_code) && nzchar(trimws(population_fred_code))){
    population_df = get_fred_series(population_fred_code)
    if (nrow(population_df) > 0){
      df_list = append_item_to_list(df_list, population_df)
    }
  }

  if (!is.na(cpi_fred_code) && nzchar(trimws(cpi_fred_code))){
    cpi_df = get_fred_series(cpi_fred_code)
    if (nrow(cpi_df) > 0){
      df_list = append_item_to_list(df_list, cpi_df)
    }
  }
  
  #######################################################################################
  # QCEW
  #######################################################################################
  # Realized that the seasonally adjusted data likely isn't reliable given that there are negative values, so
  # the raw values will be used instead.
  subset_qcew = function(df_list, industry_title){
    qcew_subset = qcew[(qcew$area_fips == qcew_msa_code) &
                         (qcew$industry_title == industry_title), c("date",
                                                                    "qtrly_estabs_count",
                                                                    "avg_wkly_wage")]
    industry_title_clean = gsub("[^a-z ]", "", tolower(industry_title)) # Used Gemini Hydrogen 4.0 for regex to remove all non-alpha characters
    industry_title_clean = gsub("  ", " ", industry_title_clean) # Replacing double spaces with one space
    industry_title_clean = gsub(" ", "_", industry_title_clean)
    qcew_subset = rename_column(qcew_subset, "qtrly_estabs_count", paste0("qcew_", industry_title_clean, "_qtrly_estabs_count"))
    qcew_subset = rename_column(qcew_subset, "avg_wkly_wage", paste0("qcew_", industry_title_clean, "_avg_wkly_wage"))
    df_list = append_item_to_list(df_list, qcew_subset)
    return(df_list)
  }
  
  industry_titles = unique(na.omit(qcew$industry_title))
  for (industry_title in industry_titles){
    df_list = subset_qcew(df_list, industry_title)
  }
  
  #######################################################################################
  # Regional Price Parities
  #######################################################################################
  subset_rpp = function(df_list, rpp_description){
    rpp_subset = rpp[(rpp$msa_code == area_fips_code) &
                       (rpp$description == rpp_description), c("date", "value")]
    rpp_description_clean = gsub("RPPs: ", "rpp_", rpp_description)
    rpp_description_clean = gsub(":", "", tolower(rpp_description_clean))
    rpp_description_clean = gsub(" ", "_", rpp_description_clean)
    rpp_subset = rename_column(rpp_subset, "value", paste0(rpp_description_clean, "_value"))
    df_list = append_item_to_list(df_list, rpp_subset)
    return(df_list)
  }
  
  rpp_descriptions = unique(na.omit(rpp$description))
  for (rpp_description in rpp_descriptions){
    df_list = subset_rpp(df_list, rpp_description)
  }
  
  #######################################################################################
  # State GDP
  #######################################################################################
  subset_state = function(df_list, state_description){
    state_subset = state_subset = state_gdp[(state_gdp$state_full == state_full) &
                                            (state_gdp$description == state_description), c("date", "value_sa")]
    state_description_clean = gsub("1/", "", state_description)
    state_description_clean = gsub("[^a-z0-9 ]", "", tolower(state_description_clean)) # Used Gemini Hydrogen 4.0 to remove all non-alpha and non-numeric characters
    state_description_clean = gsub(" ", "_", state_description_clean)
    state_subset = rename_column(state_subset, "value_sa", paste0(state_description_clean, "state_gdp_sa"))
    df_list = append_item_to_list(df_list, state_subset)
    return(df_list)
  }
  
  state_descriptions = unique(na.omit(state_gdp$description))
  for (state_description in state_descriptions){
    df_list = subset_state(df_list, state_description)
  }
  
  #######################################################################################
  # State Taxes
  #######################################################################################
  subset_taxes = function(df_list, rate_type){
    taxes_subset = state_taxes[(state_taxes$state_full == state_full) &
                                 (state_taxes$rate_type == rate_type), c("date", "rate")]
    rate_type_clean = paste0("state taxes ", tolower(rate_type))
    rate_type_clean = gsub("[^a-z0-9 ]", "", rate_type_clean)
    rate_type_clean = gsub(" ", "_", rate_type_clean)
    taxes_subset = rename_column(taxes_subset, "rate", rate_type_clean)
    df_list = append_item_to_list(df_list, taxes_subset)
    return(df_list)
  }
  
  rate_types = unique(na.omit(state_taxes$rate_type))
  # Ignoring these rate types due to multicollinearity issues with VIF
  rate_types_to_skip = c(
    "Top State PIT Rate, Adjusted for Deduction for Federal Tax Paid",
    "Top State CIT Rate, Adjusted for Deduction for Federal Tax Paid"
  )
  for (rate_type in rate_types){
    if (!(rate_type %in% rate_types_to_skip)){
      df_list = subset_taxes(df_list, rate_type)
    }
  }
  
  #######################################################################################
  # Traffic Congestion
  #######################################################################################
  traffic_congestion_subset = traffic_congestion[traffic_congestion$urban_area == traffic_congestion_urban_area, ]
  # Inspect the inputs and subset right before the failing condition
  # print(paste("City:", city, "| Urban area:", traffic_congestion_urban_area))
  area_group = traffic_congestion_subset$area_group[1]
  if (area_group == "101"){
    # Removing identifier columns (since they are no longer needed) and removing numeric columns which can't be used for prediction due to a lack of available data.
    columns_to_remove = c(
      "area_group",
      "urban_area",
      "state",
      "congested_travel_pct_of_peak_vmt",
      "congested_system_pct_of_lane_miles",
      "number_of_rush_hours",
      "commuter_stress_index",
      "annual_excess_fuel_consumed_total_gallons", # Data exists for this column, but per auto commuter is more interesting.
      "annual_hours_of_delay_total_person_hours", # Data exists for this column, but per auto commuter is more interesting.
      "annual_congestion_cost_total_in_millions_of_2024_dollars" # Data exists for this column, but per auto commuter is more interesting.
    )
    
    # Used Gemini Hydrogen 4.0 for column exclusion logic
    traffic_congestion_subset = traffic_congestion_subset[, !(names(traffic_congestion_subset) %in% columns_to_remove), drop = FALSE]
    df_list = append_item_to_list(df_list, traffic_congestion_subset)
  }
  
  # Used Gemini Hydrogen 4.0 to combine all dataframes based on date.
  combined_df = merged_df <- Reduce(function(x, y) merge(x, y, by = "date", all = TRUE), df_list)
  return(combined_df)
}

#######################################################################################
# Iterating through each metro_mapping row dataframe to create full city dataframes
#######################################################################################
for (row_index in 1:nrow(metro_mappings)){
  row = metro_mappings[row_index, ]
  current_city = row$city
  region_id = row$region_id # Including region_id in table name as it links with ZHVI data.
  current_state = tolower(row$state)
  current_city = gsub("[^a-z ]", "", tolower(current_city)) # Used Gemini Hydrogen 4.0 for regex to remove all non-alpha characters
  current_city = gsub(" ", "_", current_city)
  
  table_name = paste0(current_city, "_", current_state, "_", region_id)
  
  city_msa_dataframe = create_msa_dataframe(row)
  # There are rows with values from 2026 Q4 and beyond which should be ignored for now, 
  # as 2026 Q4 data is incomplete (we are still currently living in 2026 Q4).
  city_msa_dataframe$date = as_date(city_msa_dataframe$date) # lubridate usage courtesy of Gemini Hydrogen 4.0
  city_msa_dataframe = city_msa_dataframe[city_msa_dataframe$date <= "2026-07-01", ]
  
  # Used Gemini Hydrogen 4.0 to remove rows which have an NA value at 2024 Q4. This is because if there isn't any data up to this point,
  # the variable likely isn't worth considering for prediction.
  target_rows = which(city_msa_dataframe$date == "2024-10-01")
  cols_to_keep = colSums(is.na(city_msa_dataframe[target_rows, , drop = FALSE])) == 0
  city_msa_dataframe = city_msa_dataframe[, cols_to_keep, drop = FALSE]
  
  # Used Gemini Hydrogen 4.0 to find the necessary logic required to save the city dataframe as a database table.
  # Saving it here is preferable so the city data doesn't have to be re-integrated with every run (and for dashboarding purposes)
  # Convert Date to "YYYY-MM-DD" character strings before dbWriteTable()
  city_msa_dataframe$date = format(city_msa_dataframe$date, "%Y-%m-%d")
  dbWriteTable(city_con, name = table_name, value = city_msa_dataframe, overwrite = TRUE)
}