#######################################################################################
# The purpose of this file is to generate forecasts for each of the four different 
# housing price types per city using ARIMA, Regression with ARIMA, VAR, DFM, and NNETAR models.
#######################################################################################

library(RcppTOML)
library(DBI)
library(RSQLite)
library(dplyr)
library(tidyr)
library(tibble)
library(glue)
library(lubridate)
library(caret)
library(car)
library(tseries)
library(xts)
library(fredr) 
library(quantmod)
library(ggplot2)
library(urca)
library(olsrr)
library(zoo)
library(dynlm)
library(dplyr)
library(patchwork)
library(readxl)
library(lubridate)
library(fpp2)
library(vars)
library(lmtest)
library(stringr)

# Loading Tables From Database


# Used Gemini Hydrogen 4.0 to set the working directory to the location of this file.
setwd(dirname(this.path::this.dir()))
# Used Gemini hydrogen 4.0 to load all functions from other .R scripts
source("modeling/ensure_stationarity.R")
source("modeling/remove_multicollinearity.R")

# Used Gemini Hydrogen 4.0 for TOML reading and database connection logic
config = parseTOML("config_template.toml")
database_path = config$DATABASE$database_path
city_database_path = config$DATABASE$city_database_path
prediction_database_path = config$DATABASE$prediction_database_path
forecast_date = as.Date(config$CONSTANTS$forecast_date)

# Establishing SQLite database connection
con = dbConnect(RSQLite::SQLite(), dbname = database_path)
city_con = dbConnect(RSQLite::SQLite(), dbname = city_database_path)
prediction_con = dbConnect(RSQLite::SQLite(), dbname = prediction_database_path)

# Ensures that the connection closes automatically
on.exit(dbDisconnect(con), add = TRUE)
on.exit(dbDisconnect(city_con), add = TRUE)
on.exit(dbDisconnect(prediction_con), add = TRUE)

# Reading all tables into a named list of dataframes
tables = dbListTables(con)
housing_tables = setNames(
  lapply(tables, function(tbl) dbReadTable(con, tbl)),
  tables
)

tables = dbListTables(city_con)
city_tables = setNames(
  lapply(tables, function(tbl) dbReadTable(city_con, tbl)),
  tables
)


# Defining train/test split function


# Used Gemini Hydrogen 4.0 to get a train/test split, where the test data is comprised of the 4 most recent rows and the remainder is train data.
get_train_test_split = function(df, n = 4) {
  df_before_forecast = df[df$date < forecast_date, ]
  df_forecast = df[df$date >= forecast_date, ] # Dataset used for forecasting
  dates = if (inherits(df_before_forecast$date, c("Date", "POSIXt"))) df_before_forecast$date else as.Date(df$date)
  
  # Get the n most recent distinct dates (excluding NAs)
  recent_dates = head(sort(unique(dates), decreasing = TRUE), n)
  
  # Logical mask so NA dates go cleanly into `other` rather than being dropped
  is_recent = !is.na(dates) & (dates %in% recent_dates)
  
  train_test_split = list(
    test = df_before_forecast[is_recent, , drop = FALSE],
    train  = df_before_forecast[!is_recent, , drop = FALSE],
    forecast = df_forecast,
    full_train = df_before_forecast # This contains all data used to train the "final" model before making a 2027 forecast.
  )
  
  return(train_test_split)
}


# Defining useful constants


dependent_variable_columns = c(
  "condo_co_op_home_price",
  "single_family_home_price",
  "single_family_rental_price",
  "multifamily_rental_price"
)

columns_to_ignore = unique(c("date", dependent_variable_columns))

stationarity_columns_to_ignore = c(
  "state_taxes_top_state_pit_rate",
  "state_taxes_top_state_pit_rate_adjusted_for_deduction_for_federal_tax_paid",
  "state_taxes_top_state_cit_rate",
  "state_taxes_top_state_cit_rate_adjusted_for_deduction_for_federal_tax_paid",
  "state_taxes_state_gst_rate"
)

growth_rate_columns = c(
  "GDPC1"
)


# Defining useful functions


# Used Gemini Hydrogen 4.0 to get logic for appending an item to the end of a list, made it a function for reusability.
append_item_to_list = function(current_list, item){
  current_list[[length(current_list) + 1]] = item
  return (current_list)
}



# Used Gemini Hydrogen 4.0 to generate a function which will shift all rows back (except for the dependent variable) by a specified number of quarters. In this case, I am shifting back by 4 quarters to generate predictions for the year 2027 using existing data.
lag_feature_columns = function(df, dependent_variable, n = 4) {
  if (!"date" %in% names(df)) {
    stop("Column 'date' not found in dataframe.")
  }
  if (n < 0 || n != as.integer(n)) {
    stop("n must be a non-negative integer.")
  }
  
  # Detect existing date ordering (ascending vs. descending) before adding new rows
  existing_dates = as.Date(df[["date"]])
  valid_dates = existing_dates[!is.na(existing_dates)]
  is_descending = length(valid_dates) >= 2 && valid_dates[1] > valid_dates[length(valid_dates)]
  
  # Add target forecast dates if they do not already exist in df
  #target_dates = as.Date(c("2026-10-01", "2027-01-01", "2027-04-01", "2027-07-01"))
  # Generate n - 1 quarter-start target dates starting from forecast_date
  forecast_date = as.Date(forecast_date)
  if (is.na(forecast_date)) {
    stop("forecast_date must be a valid Date or date string (e.g., '2026-10-01').")
  }
  q_month = ((as.integer(format(forecast_date, "%m")) - 1L) %/% 3L) * 3L + 1L
  quarter_start = as.Date(sprintf("%s-%02d-01", format(forecast_date, "%Y"), q_month))
  
  target_dates = if (n > 1) {
    seq(from = quarter_start, by = "quarter", length.out = n)
  } else {
    as.Date(character(0))
  }
  missing_dates = target_dates[!(target_dates %in% valid_dates)]
  
  if (length(missing_dates) > 0) {
    # Create typed NA rows matching all existing column classes
    new_rows = df[rep(NA_integer_, length(missing_dates)), , drop = FALSE]
    
    if (inherits(df[["date"]], "Date")) {
      new_rows[["date"]] = missing_dates
    } else if (inherits(df[["date"]], "POSIXt")) {
      tz_val = attr(df[["date"]], "tzone")
      new_rows[["date"]] = as.POSIXct(missing_dates, tz = if (is.null(tz_val)) "UTC" else tz_val)
    } else {
      new_rows[["date"]] = as.character(missing_dates)
    }
    
    df = rbind(df, new_rows)
    rownames(df) = NULL
    
    # Keep rows in their original chronological direction so lag offsets align by quarter
    order_idx = order(as.Date(df[["date"]]), decreasing = is_descending)
    df = df[order_idx, , drop = FALSE]
    rownames(df) = NULL
  }
  
  if (n == 0) {
    return(df)
  }
  
  feature_cols = setdiff(names(df), c("date", dependent_variable))
  missing_cols = setdiff(feature_cols, names(df))
  if (length(missing_cols) > 0) {
    stop(paste("Columns not found in dataframe:", paste(missing_cols, collapse = ", ")))
  }
  
  n_rows = nrow(df)
  
  for (col_name in feature_cols) {
    vec = df[[col_name]]
    
    if (n >= n_rows) {
      df[[col_name]] = vec[rep(NA_integer_, n_rows)]
    } else if (is_descending) {
      # Newest-first: pull values from n rows further down (earlier in time)
      df[[col_name]] = vec[c(seq(n + 1, n_rows), rep(NA_integer_, n))]
    } else {
      # Oldest-first: shift values down by n rows (lagging back n quarters in time)
      df[[col_name]] = vec[c(rep(NA_integer_, n), seq_len(n_rows - n))]
    }
    
    # Increment existing _lagX by n, or add _lag<n> if unlagged
    if (grepl("_lag[0-9]+", col_name)) {
      current_lag = as.integer(sub(".*_lag([0-9]+).*", "\\1", col_name))
      new_lag = current_lag + n
      new_col_name = sub("_lag[0-9]+", paste0("_lag", new_lag), col_name)
    } else if (grepl("_(first_difference|growth_rate)$", col_name)) {
      new_col_name = sub("_(first_difference|growth_rate)$", paste0("_lag", n, "_\\1"), col_name)
    } else {
      new_col_name = paste0(col_name, "_lag", n)
    }
    
    names(df)[names(df) == col_name] = new_col_name
  }
  
  return(df)
}



# RMSE, MAE, MSLE, and SMAPE are my primary model performance metrics
rmse = function(predicted_values, actual_values){
  rmse_value = sqrt(
    mean(
      (predicted_values - actual_values)^2
    )
  )
  return(rmse_value)
}

mae = function(predicted_values, actual_values){
  mae_value = mean(
    abs(
      predicted_values - actual_values
    )
  )
  return(mae_value)
}

msle = function(predicted_values, actual_values){
  msle_value = mean(
    (log(predicted_values) - log(actual_values))^2
  )
  return(msle_value)
}

# Pulled from H14c_ensemble.R
smape <- function(forecast, actual) {
  mean(
    200 * abs(actual - forecast) / (abs(actual) + abs(forecast)),
    na.rm = TRUE
  )
}

# Pulled from H14c_ensemble.R
# Changed step size m to 1 because the data is already seasonally adjusted
mase <- function(forecast, actual, train, m = 1) {
  
  train <- as.numeric(train)
  actual <- as.numeric(actual)
  forecast <- as.numeric(forecast)
  
  scale <- mean(abs(diff(train, lag = round(m))), na.rm = TRUE)
  
  if (is.na(scale) || scale == 0) {
    scale <- mean(abs(diff(train, lag = 1)), na.rm = TRUE)
  }
  
  if (is.na(scale) || scale == 0) {
    return(NA_real_)
  }
  
  mean(abs(actual - forecast), na.rm = TRUE) / scale
}

# Get all relevant performance metrics
calculate_performance_metrics = function(predicted_values, actual_values, train_values){
  performance_metrics = list(
    rmse = rmse(predicted_values, actual_values),
    mae = mae(predicted_values, actual_values),
    msle = msle(predicted_values, actual_values),
    smape = smape(predicted_values, actual_values),
    mase = mase(predicted_values, actual_values, train_values)
  )
}

# Used Gemini Hydrogen 4.0 to write a function to select the best set of performance metrics
# out of a list of performance metrics. The current logic is that if a set of performance
# metrics has at least 3 out of 5 overall best values, then that is the best.
# Otherwise, use the set with the lowest RMSE value.
select_best_model <- function(metrics_list) {
  if (length(metrics_list) == 0) {
    stop("metrics_list cannot be empty.")
  }
  if (length(metrics_list) == 1) {
    return(1L)
  }
  
  metric_names <- c("rmse", "mae", "msle", "smape", "mase")
  win_counts <- integer(length(metrics_list))
  
  for (metric in metric_names) {
    vals <- sapply(metrics_list, function(m) m[[metric]])
    
    # Skip the metric if all models produced NA/NaN (e.g., negative values in MSLE)
    if (all(is.na(vals))) next
    
    min_val <- min(vals, na.rm = TRUE)
    winners <- which(!is.na(vals) & vals == min_val)
    win_counts[winners] <- win_counts[winners] + 1L
  }
  
  # Return the index if a single model holds at least 3 best metrics
  majority_winners <- which(win_counts >= 3L)
  if (length(majority_winners) == 1L) {
    return(majority_winners)
  }
  
  # Otherwise, return the index with the lowest RMSE
  rmse_vals <- sapply(metrics_list, function(m) m[["rmse"]])
  return(which.min(rmse_vals))
}


# Most of the time the dependent variable predictions are going to be based on a first_difference,
# so the predicted values need to be converted from 
convert_prediction_units = function(current_predictions, last_value, dependent_variable){
  # First, it needs to be evaluated if "_first_difference" is contained in the dependent_variable name at all.
  # If "_first_difference" is not in there, then no conversion is necessary
  if (grepl("first_difference", dependent_variable)){
    current_predictions = last_value + cumsum(current_predictions)
  }
  return(current_predictions)
}



# Used Gemini Hydrogen 4.0 to convert a dataframe to ts
convert_df_to_ts = function(df){
  new_ts = ts(
    df[, setdiff(names(df), "date"), drop = FALSE],
    start = c(lubridate::year(df$date[1]), lubridate::quarter(df$date[1])),
    frequency = 4
  )
  return(new_ts)
}



# Used Gemini Hydrogen 4.0 to scale raw_train_ts by its standard deviation before fitting StructTS.
# This is to resolve the error below:
# Error in optim(init[mask], getLike, method = "L-BFGS-B", lower = rep(0, : L-BFGS-B needs finite values of 'fn'
# The problem was not solved fully, so try catch was implemented to skip over the model if there are any errors
fit_and_forecast_struct_ts <- function(train_ts, type, h = 4) {
  scale_factor <- sd(train_ts, na.rm = TRUE)
  if (is.na(scale_factor) || scale_factor == 0) {
    scale_factor <- 1
  }
  
  scaled_ts <- train_ts / scale_factor
  
  tryCatch({
    model <- StructTS(scaled_ts, type = type)
    fc <- forecast(model, h = h)
    return(as.numeric(fc$mean) * scale_factor)
  }, error = function(e) {
    message(sprintf("StructTS (%s) failed: %s", type, e$message))
    return(NULL)
  })
}

# Defining function to break down a dataset into principal components
calculate_principal_components = function(complete_train_df, dependent_variable){
  principal_component_subset = complete_train_df[, !(names(complete_train_df) %in% c("date", dependent_variable_columns, dependent_variable)), drop = FALSE]
  # Used Gemini Hydrogen 4.0 to remove columns which might be completely constant (such as state tax rate).
  non_constant = sapply(principal_component_subset, function(x) sd(x, na.rm = TRUE) > 0)
  principal_component_subset = principal_component_subset[, non_constant, drop = FALSE]
  scaled_principal_component_subset = prcomp(principal_component_subset, scale = TRUE)
  return(scaled_principal_component_subset)
}

# Defining function to fit a DFM model given a number of principal components and VAR lags and return the model predictions.
# This function is based on my submission from Assignment 7.
fit_and_forecast_dfm = function(complete_train_df,
                                principal_component_df,
                                dependent_variable,
                                number_of_principal_components,
                                number_of_lags_to_include){
  pcs = principal_component_df$x[, 1:number_of_principal_components]
  pcs_with_date = cbind(complete_train_df[, 1, drop = FALSE], pcs) # The first column is the date column.
  pcs_ts = convert_df_to_ts(pcs_with_date)
  
  data = data.frame(complete_train_df[[dependent_variable]], pcs_ts)
  
  colnames(data)[1] = dependent_variable
  
  # Used Gemini Hydrogen 4.0 to ensure the lm formula would work
  lm_fit = lm(as.formula(paste(dependent_variable, "~ .")),data)
  
  var_model = VAR(pcs_ts, p = number_of_lags_to_include, type = "both")
  
  principal_component_forecast = predict(var_model, n.ahead = 4, ci = 0.95)
  
  # Used Gemini Hydrogen 4.0 to dynamically name/organize the principal component forecasst dataframe.
  pc_names <- paste0("PC", 1:number_of_principal_components)
  pc_fcst <- as.data.frame(
    lapply(pc_names, function(name) principal_component_forecast$fcst[[name]][, "fcst"])
  )
  colnames(pc_fcst) <- pc_names
  
  dfm_predictions = predict(lm_fit, newdata = pc_fcst)
  
  return(dfm_predictions)
}

# Used Gemini Hydrogen 4.0 to write this script to remove constant columns before they enter the ensure_stationarity check
remove_constant_columns = function(df, protected_cols = c("date")) {
  keep_col = sapply(names(df), function(col_name) {
    if (col_name %in% protected_cols) {
      return(TRUE)
    }
    non_na_vals = na.omit(df[[col_name]])
    length(unique(non_na_vals)) > 1
  })
  
  return(df[, keep_col, drop = FALSE])
}


# Updating column lags to align all data for each date


start_time = Sys.time()
cat("Begin at", start_time)
# Used Gemini Hydrogen 4.0 to iterate through all_tables
list_of_performance_metrics = list()
add_performance_metrics = function(list_of_performance_metrics, performance_metrics, dependent_variable, model_name, train_model_name, region_id){
  # It is assumed performance_metrics is a list from calculate_performance_metrics
  performance_metrics_with_model_name = performance_metrics
  performance_metrics_with_model_name["dependent_variable"] = dependent_variable
  performance_metrics_with_model_name["model"] = model_name
  performance_metrics_with_model_name["train_model_name"] = train_model_name
  performance_metrics_with_model_name["region_id"] = region_id
  return (append_item_to_list(list_of_performance_metrics, performance_metrics_with_model_name))
}

list_of_predictions = list()
add_predictions = function(list_of_predictions, predictions, dependent_variable, model_name, region_id){
  # Used Gemini Hydrogen 4.0 to generate a relevant prediction dataframe
  df <- data.frame(
    "date" = as.character(seq(as.Date(forecast_date), by = "quarter", length.out = length(predictions))),
    "predicted_value" = as.numeric(predictions),
    "dependent_variable" = dependent_variable,
    "model" = model_name,
    "region_id" = region_id
  )
  return (append_item_to_list(list_of_predictions, df))
}

list_of_dependent_variables_with_insufficient_data = list()
add_insufficient_data = function(list_of_dependent_variables_with_insufficient_data, dependent_variable, number_of_observations, region_id){
  insufficient_data_list = list(
    "dependent_variable" = dependent_variable,
    "number_of_observations" = number_of_observations,
    "region_id" = region_id
  )
  return (append_item_to_list(list_of_dependent_variables_with_insufficient_data, insufficient_data_list))
}

list_of_overall_best_models_per_city_and_dependent_variable = list()
add_best_model = function(list_of_overall_best_models_per_city_and_dependent_variable, dependent_variable, model_name, region_id){
  best_model_list = list(
    "dependent_variable" = dependent_variable,
    "model" = model_name,
    "region_id" = region_id
  )
  return(append_item_to_list(list_of_overall_best_models_per_city_and_dependent_variable, best_model_list))
}

list_of_xreg_arima_coefficients = list()
add_xreg_arima_coefficients = function(list_of_xreg_arima_coefficients, xreg_arima_model, dependent_variable, model_name, region_id){
  # Used Gemini Hydrogen 4.0 to generate a relevant coefficient dataframe
  coefs = xreg_arima_model$coef[names(xreg_arima_model$coef) != "intercept"]
  if (length(coefs) == 0) {
    return(list_of_xreg_arima_coefficients)
  }
  
  se = sqrt(diag(xreg_arima_model$var.coef))
  matched_se = se[names(coefs)] # Aligns by name; inserts NA if a parameter was fixed
  
  df = data.frame(
    "dependent_variable" = dependent_variable,
    "model" = model_name,
    "region_id" = region_id,
    "coefficient" = names(coefs),
    "coefficient_value" = unname(coefs),
    "std_error" = unname(matched_se),
    row.names = NULL
  )
  return(append_item_to_list(list_of_xreg_arima_coefficients, df))
}

list_of_variables_used_in_var = list()
add_variables_used_in_var = function(list_of_variables_used_in_var, variable_vector, dependent_variable, model_name, region_id){
  df = data.frame(
    "dependent_variable" = dependent_variable,
    "model" = model_name,
    "region_id" = region_id,
    "variable" = variable_vector
  )
  return(append_item_to_list(list_of_variables_used_in_var, df))
}

list_of_most_important_pc_loadings = list()
add_important_pc_loadings = function(list_of_pc_loadings, pc_rotation, number_of_pcs, dependent_variable, model_name, region_id, number_of_most_important_predictors = 3){
  # Used Gemini Hydrogen 4.0 to get the k predictors which contributed the most to each component. By default I am evaluating the 3 most important predictors per principal component.
  top_k_df <- pc_rotation[, seq_len(number_of_pcs), drop = FALSE] |>
    as.data.frame() |>
    rownames_to_column("variable") |>
    pivot_longer(-variable, names_to = "pc", values_to = "loading") |>
    group_by(pc) |>
    slice_max(order_by = abs(loading), n = number_of_most_important_predictors) |>
    ungroup()
  
  top_k_df$dependent_variable = dependent_variable
  top_k_df$model = model_name
  top_k_df$region_id = region_id
  return(append_item_to_list(list_of_pc_loadings, top_k_df))
}

for (tbl_name in names(city_tables)) {
  #for (tbl_name in c("albuquerque_nm_394312")) {
  # Used Gemini Hydrogen 4.0 to extract the relevant region id
  region_id = str_extract(tbl_name, "\\d+$")
  city_msa_dataframe = city_tables[[tbl_name]]
  city_msa_dataframe$date = as_date(city_msa_dataframe$date) # lubridate usage courtesy of Gemini Hydrogen 4.0
  
  # Used Gemini Hydrogen 4.0 to automatically assign lags to align all columns with the most recent date row (2026 Q3)
  # 1. Sort chronologically ascending so the most recent date (2026-07-01) is the last row
  city_msa_dataframe = city_msa_dataframe[order(city_msa_dataframe$date), ]
  rownames(city_msa_dataframe) = NULL
  
  n_rows = nrow(city_msa_dataframe)
  feature_cols = setdiff(names(city_msa_dataframe), "date")
  
  # 2. Lag each feature column that stops before the final row and rename to <col>_lagX
  for (col_name in feature_cols) {
    vec = city_msa_dataframe[[col_name]]
    valid_idx = which(!is.na(vec))
    
    if (length(valid_idx) == 0) next
    
    last_valid_idx = max(valid_idx)
    lag_n = n_rows - last_valid_idx
    
    if (lag_n > 0) {
      # Shift values forward by lag_n rows, padding the earliest lag_n rows with NA
      city_msa_dataframe[[col_name]] = vec[c(rep(NA_integer_, lag_n), seq_len(n_rows - lag_n))]
      
      # Rename column to <column_name>_lagX
      names(city_msa_dataframe)[names(city_msa_dataframe) == col_name] = paste0(col_name, "_lag", lag_n)
    }
  }                                                                                                                                              
  
  # All rows are now populated in city_msa_dataframe up until 2026 Q3
  
  for (dependent_variable in dependent_variable_columns){
    # It is important to evaluate how many dependent variable observations exist. Models will only be fitted if at least 8 years worth of data (32 quarters) exists. This is so that 7 years worth of data can be used for training and testing purposes and to ensure that model performance is reasonable.
    total_dependent_variable_observations = length(na.omit(city_msa_dataframe[[dependent_variable]]))
    if (total_dependent_variable_observations < 32){
      list_of_dependent_variables_with_insufficient_data = add_insufficient_data(
        list_of_dependent_variables_with_insufficient_data, 
        dependent_variable,
        total_dependent_variable_observations,
        region_id
      )
      next
    }
    tmp_dependent_variable_performance_metrics = list() # List to keep track of individual model performances for this dependent variable and city combination
    #######################################################################################
    # Data Preparation
    #######################################################################################
    
    # Used Gemini Hydrogen 4.0 for the logic to remove all dependent variables other than the variable of interest.
    df_without_other_dependent_variables = city_msa_dataframe[, !(names(city_msa_dataframe) %in% setdiff(dependent_variable_columns, dependent_variable)), drop = FALSE]
    df_without_other_dependent_variables = remove_constant_columns(
      df_without_other_dependent_variables,
      protected_cols = c("date", dependent_variable)
    )
    shifted_df_without_other_dependent_variables = lag_feature_columns(df_without_other_dependent_variables, dependent_variable) # All columns have at least a lag of 4 or greater (meaning current values from this year can be used directly for predicting 2027 values)
    shifted_df_without_other_dependent_variables = remove_constant_columns(
      shifted_df_without_other_dependent_variables,
      protected_cols = c("date", dependent_variable)
    )
    
    # The 5th most recent value is necessary to convert any first differences to their original values for train data
    fifth_most_recent_dependent_variable_value = tail(df_without_other_dependent_variables[[dependent_variable]], 5)[1]
    actual_dependent_variable_values_test = tail(df_without_other_dependent_variables[[dependent_variable]], 4)
    
    # The most recent value is necessary to convert any first differences to their original values for 2027 forecasts
    most_recent_dependent_variable_value = tail(df_without_other_dependent_variables[[dependent_variable]], 1)
    
    # It is important to make sure that all data is sufficiently stationary. This is accomplished by using the KPSS test to evaluate if a series is stationary or not, and then taking the first difference if the series isn't stationary. For specified columns, the growth rate transformation is used instead of first differencing.
    stationary_info = ensure_stationarity(df_without_other_dependent_variables,
                                          dependent_variable,
                                          stationarity_columns_to_ignore,
                                          growth_rate_columns)
    stationary_df = stationary_info$df
    stationary_dependent_variable = stationary_info$dependent_variable
    
    shifted_stationary_info = ensure_stationarity(shifted_df_without_other_dependent_variables,
                                                  dependent_variable,
                                                  stationarity_columns_to_ignore,
                                                  growth_rate_columns)
    shifted_stationary_df = shifted_stationary_info$df
    shifted_stationary_dependent_variable = shifted_stationary_info$dependent_variable
    
    # It is important to remove all instances of multicollinearity from the dataset.
    msa_df_stationary_no_multicollinearity = remove_multicollinearity(stationary_df,
                                                                      stationary_dependent_variable,
                                                                      columns_to_ignore = columns_to_ignore,
                                                                      model_selection = "elastic_stepwise")
    
    shifted_msa_df_stationary_no_multicollinearity = remove_multicollinearity(shifted_stationary_df,
                                                                              shifted_stationary_dependent_variable,
                                                                              columns_to_ignore = columns_to_ignore,
                                                                              model_selection = "elastic_stepwise")
    
    # Used Gemini Hydrogen 4.0 to debug why some code stopped working. Lo and behold it is
    # possible that no predictors will survive the grueling remove_multicollinearity process.
    # Example: --------------------------------------------------
    # Table:             albuquerque_nm_394312
    # Dependent Variable:single_family_rental_price
    # Unshifted predictors (2): PERMIT, pce_food_and_beverages_purchased_for_off.premises_consumption_lag6_first_difference
    # Shifted predictors   (0): NONE
    # --------------------------------------------------
    # Extract the surviving predictor names from each remove_multicollinearity() result
    unshifted_predictors = setdiff(
      colnames(msa_df_stationary_no_multicollinearity),
      c("date", stationary_dependent_variable)
    )
    
    shifted_predictors = setdiff(
      colnames(shifted_msa_df_stationary_no_multicollinearity),
      c("date", shifted_stationary_dependent_variable)
    )
    
    cat(
      "--------------------------------------------------\n",
      "Table:             ", tbl_name, "\n",
      "Dependent Variable:", dependent_variable, "\n",
      "Unshifted predictors (", length(unshifted_predictors), "): ",
      if (length(unshifted_predictors) > 0) paste(unshifted_predictors, collapse = ", ") else "NONE", "\n",
      "Shifted predictors   (", length(shifted_predictors), "): ",
      if (length(shifted_predictors) > 0) paste(shifted_predictors, collapse = ", ") else "NONE", "\n",
      "--------------------------------------------------\n",
      sep = ""
    )
    
    # Getting relevant train and test splits
    msa_train_test_split = get_train_test_split(msa_df_stationary_no_multicollinearity)
    msa_train = msa_train_test_split$train
    msa_test = msa_train_test_split$test
    msa_full_train = msa_train_test_split$full_train
    msa_forecast = msa_train_test_split$forecast
    
    shifted_msa_train_test_split = get_train_test_split(shifted_msa_df_stationary_no_multicollinearity)
    shifted_msa_train = shifted_msa_train_test_split$train
    shifted_msa_test = shifted_msa_train_test_split$test
    shifted_msa_full_train = shifted_msa_train_test_split$full_train
    shifted_msa_forecast = shifted_msa_train_test_split$forecast
    
    msa_only_stationary_train_test_split = get_train_test_split(stationary_df)
    msa_only_stationary_train = msa_only_stationary_train_test_split$train
    msa_only_stationary_test = msa_only_stationary_train_test_split$test
    msa_only_stationary_full_train = msa_only_stationary_train_test_split$full_train
    msa_only_stationary_forecast = msa_only_stationary_train_test_split$forecast
    
    shifted_msa_only_stationary_train_test_split = get_train_test_split(shifted_stationary_df)
    shifted_msa_only_stationary_train = shifted_msa_only_stationary_train_test_split$train
    shifted_msa_only_stationary_test = shifted_msa_only_stationary_train_test_split$test
    shifted_msa_only_stationary_full_train = shifted_msa_only_stationary_train_test_split$full_train
    shifted_msa_only_stationary_forecast = shifted_msa_only_stationary_train_test_split$forecast
    
    # Getting single series versions of the dependent variable
    raw_train_test_split = get_train_test_split(df_without_other_dependent_variables)
    raw_train_ts_with_na = convert_df_to_ts(raw_train_test_split$train[, c("date", dependent_variable)])
    raw_train_ts = convert_df_to_ts(na.omit(raw_train_test_split$train[, c("date", dependent_variable)]))
    raw_test_ts = convert_df_to_ts(raw_train_test_split$test[, c("date", dependent_variable)])
    raw_full_train_ts = convert_df_to_ts(na.omit(raw_train_test_split$full_train[, c("date", dependent_variable)]))
    
    
    #######################################################################################
    # Fitting ARIMA models
    #######################################################################################
    # Fitting baseline ARIMA model
    baseline_arima = auto.arima(raw_train_ts)
    baseline_arima_test_forecast = forecast(baseline_arima, h = 4)
    baseline_arima_test_predicted_values = baseline_arima_test_forecast$mean
    baseline_arima_test_final_predictions = convert_prediction_units(baseline_arima_test_predicted_values,
                                                                     fifth_most_recent_dependent_variable_value,
                                                                     dependent_variable)
    baseline_arima_performance_metrics = calculate_performance_metrics(baseline_arima_test_final_predictions,
                                                                       raw_test_ts,
                                                                       raw_train_ts)
    
    ###### Re-fitting models based on entire 2026 dataset.
    baseline_arima_full = auto.arima(raw_full_train_ts)
    baseline_arima_full_forecast = forecast(baseline_arima_full, h = 4)
    baseline_arima_full_predicted_values = baseline_arima_full_forecast$mean
    baseline_arima_full_final_predictions = convert_prediction_units(baseline_arima_full_predicted_values,
                                                                     most_recent_dependent_variable_value,
                                                                     dependent_variable)
    
    baseline_arima_model_name = as.character(baseline_arima_full)
    list_of_predictions = add_predictions(
      list_of_predictions = list_of_predictions,
      predictions = baseline_arima_full_final_predictions,
      dependent_variable = dependent_variable,
      baseline_arima_model_name,
      region_id
    )
    
    baseline_arima_train_model_name = as.character(baseline_arima)
    
    list_of_performance_metrics = add_performance_metrics(
      list_of_performance_metrics = list_of_performance_metrics,
      performance_metrics = baseline_arima_performance_metrics,
      dependent_variable = dependent_variable,
      model_name = baseline_arima_model_name,
      train_model_name = baseline_arima_train_model_name,
      region_id = region_id
    )
    
    tmp_dependent_variable_performance_metrics = add_performance_metrics(
      list_of_performance_metrics = tmp_dependent_variable_performance_metrics,
      performance_metrics = baseline_arima_performance_metrics,
      dependent_variable = dependent_variable,
      model_name = baseline_arima_model_name,
      train_model_name = baseline_arima_train_model_name,
      region_id = region_id
    )
    
    # Used Gemini Hydrogen 4.0 to only run ARIMA with regressors if any regressors actually exist
    if (length(shifted_predictors) > 0) {
      tryCatch({
        # Fitting ARIMA model with regressors
        # Used Gemini Hydrogen 4.0 to fix issues with column subsetting
        train_y = convert_df_to_ts(shifted_msa_train[, c("date", shifted_stationary_dependent_variable), drop = FALSE])
        train_x = as.matrix(shifted_msa_train[, shifted_predictors, drop = FALSE])
        xreg_arima = auto.arima(train_y, xreg = train_x)
        
        test_x = as.matrix(shifted_msa_test[, shifted_predictors, drop = FALSE])
        xreg_arima_test_forecast = forecast(xreg_arima, xreg = test_x)
        xreg_arima_test_predicted_values = xreg_arima_test_forecast$mean
        xreg_arima_test_final_predictions = convert_prediction_units(xreg_arima_test_predicted_values,
                                                                     fifth_most_recent_dependent_variable_value,
                                                                     shifted_stationary_dependent_variable)
        
        xreg_arima_performance_metrics = calculate_performance_metrics(xreg_arima_test_final_predictions,
                                                                       raw_test_ts,
                                                                       raw_train_ts)
        
        
        
        train_y = convert_df_to_ts(shifted_msa_full_train[, c("date", shifted_stationary_dependent_variable), drop = FALSE])
        train_x = as.matrix(shifted_msa_full_train[, shifted_predictors, drop = FALSE])
        xreg_arima_full = auto.arima(train_y, xreg = train_x)
        
        # In this case, test_x isn't really a test set, more so the lagged values from 2026 and before which are used for predicting 2026 Q4 - 2027 Q3 prices
        test_x = as.matrix(shifted_msa_forecast[, shifted_predictors, drop = FALSE])
        xreg_arima_full_forecast = forecast(xreg_arima_full, xreg = test_x)
        xreg_arima_full_predicted_values = xreg_arima_full_forecast$mean
        xreg_arima_full_final_predictions = convert_prediction_units(xreg_arima_full_predicted_values,
                                                                     most_recent_dependent_variable_value,
                                                                     shifted_stationary_dependent_variable)
        
        xreg_arima_model_name = as.character(xreg_arima_full)
        list_of_predictions = add_predictions(
          list_of_predictions = list_of_predictions,
          predictions = xreg_arima_full_final_predictions,
          dependent_variable = dependent_variable,
          xreg_arima_model_name,
          region_id
        )
        
        list_of_xreg_arima_coefficients = add_xreg_arima_coefficients(
          list_of_xreg_arima_coefficients = list_of_xreg_arima_coefficients,
          xreg_arima_model = xreg_arima_full,
          dependent_variable = dependent_variable,
          model_name = xreg_arima_model_name,
          region_id = region_id
        )
        
        ###### Adding ARIMA performance metrics to relevant lists
        
        xreg_arima_train_model_name = as.character(xreg_arima)
        
        list_of_performance_metrics = add_performance_metrics(
          list_of_performance_metrics = list_of_performance_metrics,
          performance_metrics = xreg_arima_performance_metrics,
          dependent_variable = dependent_variable,
          model_name = xreg_arima_model_name,
          train_model_name = xreg_arima_train_model_name,
          region_id = region_id
        )
        
        tmp_dependent_variable_performance_metrics = add_performance_metrics(
          list_of_performance_metrics = tmp_dependent_variable_performance_metrics,
          performance_metrics = xreg_arima_performance_metrics,
          dependent_variable = dependent_variable,
          model_name = xreg_arima_model_name,
          train_model_name = xreg_arima_train_model_name,
          region_id = region_id
        )
      }, error = function(e){
        cat("Skipping xreg_arima for", tbl_name, "-", dependent_variable, ":", e$message, "\n")
      })
    } else {
      cat("Skipping xreg_arima for", tbl_name, "-", dependent_variable, "(0 shifted predictors)\n")
    }
    
    #######################################################################################
    # Fitting StructTS models
    #######################################################################################
    level_state_space_preds <- fit_and_forecast_struct_ts(raw_train_ts, type = "level")
    level_state_space_full_preds <- fit_and_forecast_struct_ts(raw_full_train_ts, type = "level")
    
    # For whatever reason StructTS won't fit on some of these series, and it's not really worth figuring out why. Thus, it must be skipped over instead. Gemini Hydrogen 4.0 supposed that it has something to do with the series being very smooth, but I can't say for sure.
    if (!is.null(level_state_space_preds) && !is.null(level_state_space_full_preds)) {
      level_state_space_performance_metrics <- calculate_performance_metrics(
        level_state_space_preds,
        raw_test_ts,
        raw_train_ts
      )
      level_model_name = "State Space Model (StructTS) - Level"
      
      list_of_predictions = add_predictions(
        list_of_predictions = list_of_predictions,
        predictions = level_state_space_full_preds,
        dependent_variable = dependent_variable,
        level_model_name,
        region_id
      )
      
      list_of_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = list_of_performance_metrics,
        performance_metrics = level_state_space_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = level_model_name,
        train_model_name = level_model_name,
        region_id = region_id
      )
      
      tmp_dependent_variable_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = tmp_dependent_variable_performance_metrics,
        performance_metrics = level_state_space_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = level_model_name,
        train_model_name = level_model_name,
        region_id = region_id
      )
    }
    
    trend_state_space_preds <- fit_and_forecast_struct_ts(raw_train_ts, type = "trend")
    trend_state_space_full_preds <- fit_and_forecast_struct_ts(raw_full_train_ts, type = "trend")
    
    # For whatever reason StructTS won't fit on some of these series, and it's not really worth figuring out why. Thus, it must be skipped over instead. Gemini Hydrogen 4.0 supposed that it has something to do with the series being very smooth, but I can't say for sure.
    if (!is.null(trend_state_space_preds) && !is.null(trend_state_space_full_preds)) {
      trend_state_space_performance_metrics <- calculate_performance_metrics(
        trend_state_space_preds,
        raw_test_ts,
        raw_train_ts
      )
      trend_model_name = "State Space Model (StructTS) - Trend"
      
      list_of_predictions = add_predictions(
        list_of_predictions = list_of_predictions,
        predictions = trend_state_space_full_preds,
        dependent_variable = dependent_variable,
        trend_model_name,
        region_id
      )
      
      list_of_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = list_of_performance_metrics,
        performance_metrics = trend_state_space_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = trend_model_name,
        train_model_name = trend_model_name,
        region_id = region_id
      )
      
      tmp_dependent_variable_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = tmp_dependent_variable_performance_metrics,
        performance_metrics = trend_state_space_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = trend_model_name,
        train_model_name = trend_model_name,
        region_id = region_id
      )
    }
    
    #######################################################################################
    # Fitting VAR models
    #######################################################################################
    # Used Gemini Hydrogen 4.0 to avoid fitting a VAR model if there are no additional unshifted predictors to work with. (Otherwise, an error will occur and this won't be able to run overnight)
    if (length(unshifted_predictors) > 0) {
      tryCatch({
        complete_msa_train = msa_train[complete.cases(msa_train), , drop = FALSE]
        
        # Drop any predictor that is constant within complete_msa_train (collides with type = "both" intercept)
        # For example, state taxes remaining the same might cause a crash.
        active_var_predictors = unshifted_predictors[
          sapply(complete_msa_train[, unshifted_predictors, drop = FALSE], function(x) sd(x) > 0)
        ]
        
        # This method (created using Gemini Hydrogen 4.0) is designed to ensure that too many lags won't be attempted for VAR.
        K = length(active_var_predictors) + 1L
        T_obs = nrow(complete_msa_train)
        max_feasible_lags = floor((T_obs - 4L) / (K + 1L))
        number_of_lags_to_try = min(K - 1L, max_feasible_lags)
        
        if (length(active_var_predictors) > 0 && number_of_lags_to_try >= 1L) {
          complete_msa_train_ts = convert_df_to_ts(
            complete_msa_train[, c("date", stationary_dependent_variable, active_var_predictors), drop = FALSE]
          )
          list_of_var_performance_metrics = list()
          
          for (number_of_lags_to_include in 1:number_of_lags_to_try) {
            var_model = VAR(complete_msa_train_ts, p = number_of_lags_to_include, type = "both")
            var_model_prediction = predict(var_model, n.ahead = 4, ci = 0.95)
            
            var_model_forecast = convert_prediction_units(
              var_model_prediction$fcst[[stationary_dependent_variable]][, "fcst"],
              fifth_most_recent_dependent_variable_value,
              stationary_dependent_variable
            )
            
            var_performance_metrics = calculate_performance_metrics(
              var_model_forecast,
              raw_test_ts,
              raw_train_ts
            )
            
            list_of_var_performance_metrics = append_item_to_list(list_of_var_performance_metrics, var_performance_metrics)
          }
          
          best_var_model_lag = select_best_model(list_of_var_performance_metrics)
          best_var_model_performance_metrics = list_of_var_performance_metrics[[best_var_model_lag]]
          
          ###### Re-fitting VAR model based on entire 2026 dataset.
          var_model_name = paste0("VAR(", as.character(best_var_model_lag), ")")
          
          complete_msa_full_train = msa_full_train[complete.cases(msa_full_train), , drop = FALSE]
          complete_msa_full_train_ts = convert_df_to_ts(
            complete_msa_full_train[, c("date", stationary_dependent_variable, active_var_predictors), drop = FALSE]
          )
          
          var_model_full = VAR(complete_msa_full_train_ts, p = best_var_model_lag, type = "both")
          var_model_full_prediction = predict(var_model_full, n.ahead = 4, ci = 0.95)
          
          var_model_full_forecast = convert_prediction_units(
            var_model_full_prediction$fcst[[stationary_dependent_variable]][, "fcst"],
            most_recent_dependent_variable_value,
            stationary_dependent_variable
          )
          
          list_of_predictions = add_predictions(
            list_of_predictions = list_of_predictions,
            predictions = var_model_full_forecast,
            dependent_variable = dependent_variable,
            var_model_name,
            region_id
          )
          
          list_of_performance_metrics = add_performance_metrics(
            list_of_performance_metrics = list_of_performance_metrics,
            performance_metrics = best_var_model_performance_metrics,
            dependent_variable = dependent_variable,
            model_name = var_model_name,
            train_model_name = var_model_name,
            region_id = region_id
          )
          
          tmp_dependent_variable_performance_metrics = add_performance_metrics(
            list_of_performance_metrics = tmp_dependent_variable_performance_metrics,
            performance_metrics = best_var_model_performance_metrics,
            dependent_variable = dependent_variable,
            model_name = var_model_name,
            train_model_name = var_model_name,
            region_id = region_id
          )
          
          list_of_variables_used_in_var = add_variables_used_in_var(
            list_of_variables_used_in_var = list_of_variables_used_in_var,
            variable_vector = active_var_predictors,
            dependent_variable = dependent_variable,
            model_name = var_model_name,
            region_id = region_id
          )
        } else {
          cat("Skipping VAR for", tbl_name, "-", dependent_variable, "(insufficient complete rows or non-constant predictors)\n")
        }
      }, error = function(e) {
        cat("Skipping VAR for", tbl_name, "-", dependent_variable, ":", e$message, "\n")
      })  
      
    } else {
      cat("Skipping VAR for", tbl_name, "-", dependent_variable, "(0 unshifted predictors)\n")
    }
    
    #######################################################################################
    # Fitting DFM models
    #######################################################################################
    # Used Gemini Hydrogen 4.0 to rewrite DFM model fitting code to be less error prone for edge cases with too few principal components or row observations.
    tryCatch({
      complete_msa_only_stationary = msa_only_stationary_train[complete.cases(msa_only_stationary_train), , drop = FALSE]
      principal_components_train = calculate_principal_components(complete_msa_only_stationary, stationary_dependent_variable)
      
      max_principal_components = min(7, ncol(principal_components_train$rotation))
      if (max_principal_components < 2) {
        stop("Fewer than 2 principal components available.")
      }
      
      list_of_pc_lag_combinations = list()
      list_of_dfm_performance_metrics = list()
      T_dfm = nrow(complete_msa_only_stationary)
      
      for (number_of_principal_components in 2:max_principal_components) {
        max_feasible_lags = floor((T_dfm - 4L) / (number_of_principal_components + 1L))
        number_of_lags_to_try = min(max_principal_components - 1L, max_feasible_lags)
        if (number_of_lags_to_try < 1L) next
        
        for (number_of_lags in 1:number_of_lags_to_try) {
          pc_lag_combination = list(
            principal_components = number_of_principal_components,
            lags = number_of_lags
          )
          
          dfm_predictions = fit_and_forecast_dfm(
            complete_msa_only_stationary,
            principal_components_train,
            stationary_dependent_variable,
            number_of_principal_components,
            number_of_lags
          )
          
          dfm_forecast = convert_prediction_units(dfm_predictions, fifth_most_recent_dependent_variable_value, stationary_dependent_variable)
          
          dfm_performance_metrics = calculate_performance_metrics(
            dfm_forecast,
            raw_test_ts,
            raw_train_ts
          )
          
          list_of_pc_lag_combinations = append_item_to_list(list_of_pc_lag_combinations, pc_lag_combination)
          list_of_dfm_performance_metrics = append_item_to_list(list_of_dfm_performance_metrics, dfm_performance_metrics)
        }
      }
      
      if (length(list_of_dfm_performance_metrics) == 0) {
        stop("No valid DFM candidate models succeeded.")
      }
      
      best_dfm_index = select_best_model(list_of_dfm_performance_metrics)
      best_pc_lag_combination = list_of_pc_lag_combinations[[best_dfm_index]]
      best_dfm_performance_metrics = list_of_dfm_performance_metrics[[best_dfm_index]]
      
      best_lag = best_pc_lag_combination$lags
      best_pcs = best_pc_lag_combination$principal_components
      dfm_model_name = paste0("DFM - ", as.character(best_pcs), " PCs, VAR(", as.character(best_lag), ")")
      
      complete_msa_full_only_stationary = msa_only_stationary_full_train[complete.cases(msa_only_stationary_full_train), , drop = FALSE]
      principal_components_full_train = calculate_principal_components(complete_msa_full_only_stationary, stationary_dependent_variable)
      
      dfm_full_predictions = fit_and_forecast_dfm(
        complete_msa_full_only_stationary,
        principal_components_full_train,
        stationary_dependent_variable,
        best_pcs,
        best_lag
      )
      
      dfm_full_forecast = convert_prediction_units(dfm_full_predictions, most_recent_dependent_variable_value, stationary_dependent_variable)
      
      list_of_predictions = add_predictions(
        list_of_predictions = list_of_predictions,
        predictions = dfm_full_forecast,
        dependent_variable = dependent_variable,
        dfm_model_name,
        region_id
      )
      
      list_of_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = list_of_performance_metrics,
        performance_metrics = best_dfm_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = dfm_model_name,
        train_model_name = dfm_model_name,
        region_id = region_id
      )
      
      tmp_dependent_variable_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = tmp_dependent_variable_performance_metrics,
        performance_metrics = best_dfm_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = dfm_model_name,
        train_model_name = dfm_model_name,
        region_id = region_id
      )
      
      list_of_most_important_pc_loadings = add_important_pc_loadings(
        list_of_pc_loadings = list_of_most_important_pc_loadings,
        pc_rotation = principal_components_full_train$rotation,
        number_of_pcs = best_pcs,
        dependent_variable = dependent_variable,
        model_name = dfm_model_name,
        region_id = region_id
      )
    }, error = function(e) {
      cat("Skipping DFM for", tbl_name, "-", dependent_variable, ":", e$message, "\n")
    })
    
    #######################################################################################
    # Fitting NNETAR models (Neural Network Autoregression)
    #######################################################################################
    # Used Gemini Hydrogen 4.0 to fit a NNETAR model with regressors using principal components.
    # 2. Multivariate NNETAR with PCA regressors (analogous to xreg_arima)
    # nnetar() errors on leading NAs in xreg/y, so filter to complete training rows first
    
    # Try Catch is used in case NNETAR fails for any reason, as figuring out why it didn't work isn't worth the time, energy, and effort (relative to the rest of the project).
    tryCatch({
      complete_shifted_train = shifted_msa_only_stationary_train[complete.cases(shifted_msa_only_stationary_train), , drop = FALSE]
      complete_shifted_full_train = shifted_msa_only_stationary_full_train[complete.cases(shifted_msa_only_stationary_full_train), , drop = FALSE]
      
      if (nrow(complete_shifted_train) < 10) {
        stop("Fewer than 10 complete shifted training rows.")
      }
      
      principal_components_train = calculate_principal_components(complete_shifted_train, shifted_stationary_dependent_variable)
      nnetar_train_y = convert_df_to_ts(
        complete_shifted_train[, c("date", shifted_stationary_dependent_variable), drop = FALSE]
      )
      
      max_principal_components = min(7, ncol(principal_components_train$rotation))
      if (max_principal_components < 2) {
        stop("Fewer than 2 principal components available.")
      }
      
      principal_component_candidates = 2:max_principal_components
      list_of_nnetar_performance_metrics = list()
      valid_candidates = integer(0)
      
      for (num_pcs in principal_component_candidates) {
        nnetar_train_x = as.matrix(principal_components_train$x[, 1:num_pcs, drop = FALSE])
        nnetar_test_x = as.matrix(
          predict(principal_components_train, newdata = shifted_msa_only_stationary_test)[, 1:num_pcs, drop = FALSE]
        )
        
        if (anyNA(nnetar_test_x)) next
        
        set.seed(116)
        xreg_nnetar = nnetar(
          nnetar_train_y,
          xreg = nnetar_train_x,
          P = 0, # According to Gemini Hydrogen 4.0, P = 0 is best because the series data is already seasonally adjusted
          size = 3,
          decay = 0.1,
          MaxNWts = 5000
        )
        xreg_nnetar_test_forecast = forecast(xreg_nnetar, xreg = nnetar_test_x, h = 4)
        
        xreg_nnetar_test_final_predictions = convert_prediction_units(
          as.numeric(xreg_nnetar_test_forecast$mean),
          fifth_most_recent_dependent_variable_value,
          shifted_stationary_dependent_variable
        )
        xreg_nnetar_performance_metrics = calculate_performance_metrics(
          xreg_nnetar_test_final_predictions,
          raw_test_ts,
          raw_train_ts
        )
        
        valid_candidates = c(valid_candidates, num_pcs)
        list_of_nnetar_performance_metrics = append_item_to_list(list_of_nnetar_performance_metrics, xreg_nnetar_performance_metrics)
      }
      
      if (length(list_of_nnetar_performance_metrics) == 0) {
        stop("No valid NNETAR candidate models succeeded.")
      }
      
      best_nnetar_index = select_best_model(list_of_nnetar_performance_metrics)
      best_nnetar_pcs = valid_candidates[best_nnetar_index]
      best_nnetar_performance_metrics = list_of_nnetar_performance_metrics[[best_nnetar_index]]
      
      # Re-fitting NNETAR model based on entire 2026 dataset
      nnetar_model_name = paste0("NNETAR - ", as.character(best_nnetar_pcs), " PCs")
      principal_components_full_train = calculate_principal_components(complete_shifted_full_train, shifted_stationary_dependent_variable)
      
      nnetar_full_train_y = convert_df_to_ts(
        complete_shifted_full_train[, c("date", shifted_stationary_dependent_variable), drop = FALSE]
      )
      nnetar_full_train_x = as.matrix(principal_components_full_train$x[, 1:best_nnetar_pcs, drop = FALSE])
      nnetar_forecast_x = as.matrix(
        predict(principal_components_full_train, newdata = shifted_msa_only_stationary_forecast)[, 1:best_nnetar_pcs, drop = FALSE]
      )
      
      if (anyNA(nnetar_forecast_x)) {
        stop("NAs present in 2027 forecast PC matrix.")
      }
      
      set.seed(116)
      xreg_nnetar_full = nnetar(
        nnetar_full_train_y,
        xreg = nnetar_full_train_x,
        P = 0,
        size = 3,
        decay = 0.1,
        MaxNWts = 5000
      )
      xreg_nnetar_full_forecast = forecast(xreg_nnetar_full, xreg = nnetar_forecast_x, h = 4)
      
      xreg_nnetar_full_final_predictions = convert_prediction_units(
        as.numeric(xreg_nnetar_full_forecast$mean),
        most_recent_dependent_variable_value,
        shifted_stationary_dependent_variable
      )
      
      list_of_predictions = add_predictions(
        list_of_predictions = list_of_predictions,
        predictions = xreg_nnetar_full_final_predictions,
        dependent_variable = dependent_variable,
        nnetar_model_name,
        region_id
      )
      list_of_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = list_of_performance_metrics,
        performance_metrics = best_nnetar_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = nnetar_model_name,
        train_model_name = nnetar_model_name,
        region_id = region_id
      )
      tmp_dependent_variable_performance_metrics = add_performance_metrics(
        list_of_performance_metrics = tmp_dependent_variable_performance_metrics,
        performance_metrics = best_nnetar_performance_metrics,
        dependent_variable = dependent_variable,
        model_name = nnetar_model_name,
        train_model_name = nnetar_model_name,
        region_id = region_id
      )
      list_of_most_important_pc_loadings = add_important_pc_loadings(
        list_of_pc_loadings = list_of_most_important_pc_loadings,
        pc_rotation = principal_components_full_train$rotation,
        number_of_pcs = best_nnetar_pcs,
        dependent_variable = dependent_variable,
        model_name = nnetar_model_name,
        region_id = region_id
      )
    }, error = function(e) {
      cat("Skipping NNETAR for", tbl_name, "-", dependent_variable, ":", e$message, "\n")
    })
    
    #######################################################################################
    # Determining the best model
    #######################################################################################
    
    # At long last, it is finally time for tmp_dependent_variable_performance_metrics to come in handy. It will be used to determine the best model for this particular dependent variable and city.
    tmp_best_model_index = select_best_model(tmp_dependent_variable_performance_metrics)
    
    best_model_metrics = tmp_dependent_variable_performance_metrics[[tmp_best_model_index]]
    
    best_model_name = best_model_metrics$model
    
    list_of_overall_best_models_per_city_and_dependent_variable = add_best_model(
      list_of_overall_best_models_per_city_and_dependent_variable = list_of_overall_best_models_per_city_and_dependent_variable,
      dependent_variable = dependent_variable,
      model_name = best_model_name,
      region_id = region_id
    )
    
    end_time = Sys.time()
  }
  
  # Once all 4 MSA predictions are made, it is time to add the current tables to the prediction database.
  
  performance_metric_df = bind_rows(list_of_performance_metrics)
  prediction_df = bind_rows(list_of_predictions)
  insufficient_data_df = bind_rows(list_of_dependent_variables_with_insufficient_data)
  best_models_df = bind_rows(list_of_overall_best_models_per_city_and_dependent_variable)
  xreg_arima_coefficients_df = bind_rows(list_of_xreg_arima_coefficients)
  var_variables_df = bind_rows(list_of_variables_used_in_var)
  important_pc_loadings_df = bind_rows(list_of_most_important_pc_loadings)
  
  dbWriteTable(prediction_con, name = "performance_metrics", value = performance_metric_df, overwrite = TRUE)
  dbWriteTable(prediction_con, name = "predictions", value = prediction_df, overwrite = TRUE)
  dbWriteTable(prediction_con, name = "best_models", value = best_models_df, overwrite = TRUE)
  dbWriteTable(prediction_con, name = "xreg_arima_coefficients", value = xreg_arima_coefficients_df, overwrite = TRUE)
  dbWriteTable(prediction_con, name = "var_variables", value = var_variables_df, overwrite = TRUE)
  dbWriteTable(prediction_con, name = "important_pc_loadings", value = important_pc_loadings_df, overwrite = TRUE)
  
  if (nrow(insufficient_data_df) > 0 && ncol(insufficient_data_df) > 0){
    dbWriteTable(prediction_con, name = "insufficient_data", value = insufficient_data_df, overwrite = TRUE)
  }
  
}

end_time = Sys.time()
cat("Done at", end_time, "but started at", start_time)
