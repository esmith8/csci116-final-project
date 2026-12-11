#######################################################################################
# The purpose of this file is to evaluate if a column is stationary or not.
# If a column is not stationary, it is replaced with the growth rate.
#######################################################################################

library(urca)
library(dplyr)
library(xts)

# Because there are 0 values from first_difference due to the fact that some columns were based on annual values and the year isn't over,
# I had Gemini Hydrogen 4.0 write a function to shift the values of that column further so the string of 0 values doesn't persist.

adjust_recent_year_zero_lags = function(df, date_col = "date") {
  if (!date_col %in% names(df)) {
    stop(paste("Column", date_col, "not found in dataframe."))
  }
  
  dates = as.Date(df[[date_col]])
  valid_dates = dates[!is.na(dates)]
  if (length(valid_dates) == 0) {
    stop("No valid dates found in date column.")
  }
  
  # Identify all rows belonging to the most recent year in the dataset
  years = as.integer(format(dates, "%Y"))
  most_recent_year = max(years, na.rm = TRUE)
  recent_year_idx = which(years == most_recent_year)
  n = length(recent_year_idx)
  
  if (n == 0 || n >= nrow(df)) {
    return(df)
  }
  
  # Detect whether df is ordered newest-first (descending) or oldest-first (ascending)
  is_descending = valid_dates[1] >= valid_dates[length(valid_dates)]
  
  candidate_cols = setdiff(names(df), date_col)
  
  for (col in candidate_cols) {
    # Only evaluate numeric columns ending in "_first_difference"
    if (!grepl("_first_difference$", col) || !is.numeric(df[[col]])) {
      next
    }
    
    recent_vals = df[[col]][recent_year_idx]
    
    # Check if every non-NA value in the most recent year is 0 (using tolerance for floating-point diffs)
    if (!all(is.na(recent_vals)) && all(abs(recent_vals) < 1e-12, na.rm = TRUE)) {
      # Shift older values forward by n rows so the prior year's non-zero diff moves into the current year
      if (is_descending) {
        df[[col]] = c(df[[col]][(n + 1):nrow(df)], rep(NA_real_, n))
      } else {
        df[[col]] = c(rep(NA_real_, n), df[[col]][1:(nrow(df) - n)])
      }
      
      # Increment existing _lagX by n, or insert _lag<n> before _first_difference if unlagged
      if (grepl("_lag[0-9]+", col)) {
        current_lag = as.integer(sub(".*_lag([0-9]+).*", "\\1", col))
        new_lag = current_lag + n
        new_col_name = sub("_lag[0-9]+", paste0("_lag", new_lag), col)
      } else {
        new_col_name = sub("_first_difference$", paste0("_lag", n, "_first_difference"), col)
      }
      
      names(df)[names(df) == col] = new_col_name
    }
  }
  
  return(df)
}

check_stationarity = function(variable_xts){
  variable_is_stationary = TRUE
  # KPSS Test: test-stat is bigger than 1% critical value, reject the null (series is NOT stationary).
  kpss_summary = variable_xts %>% ur.kpss %>% summary()
  
  # For whatever reason the @ symbol has to be used instead of $ to get things out of the summary object
  test_statistic = kpss_summary@teststat
  
  one_percent_critical_value = kpss_summary@cval[, "1pct"]
  if (test_statistic >= one_percent_critical_value){
    variable_is_stationary = FALSE
  }
  return(variable_is_stationary)
}

ensure_stationarity = function(df, 
                               dependent_variable,
                               columns_to_ignore = c(),
                               growth_rate_columns = c()){
  updated_dependent_variable = dependent_variable
  
  #######################################################################################
  # Identifying dependent variable start date
  #######################################################################################
  # Used Gemini Hydrogen 4.0 to find the most recent date where the dependent variable is
  # not NA, which informs the most recent date to use to pass into the subset for check_stationarity.
  # This is done to evaluate stationarity based only on data that will actually be used for
  # modeling and prediction purposes.
  
  # Identify rows where dependent_variable is NOT NA (or NULL if stored as a list-column)
  col_values = df[[dependent_variable]]
  is_present = if (is.list(col_values)) {
    vapply(col_values, function(x) !is.null(x) && length(x) > 0 && !all(is.na(x)), logical(1))
  } else {
    !is.na(col_values)
  }
  
  dates = as.Date(df[["date"]])
  valid_dates = dates[is_present]
  date_cutoff = max(valid_dates)
  
  #######################################################################################
  # Evaluating which columns are not stationary
  #######################################################################################
  # Used Gemini Hydrogen 4.0 to evaluate the stationarity of each column
  # and determine whether a growth rate or first difference transformation can be applied.
  candidate_cols = setdiff(names(df), c("date", columns_to_ignore))
  
  for (col in candidate_cols) {
    # Subset to observations on or before date_cutoff with non-missing values
    subset_idx = !is.na(dates) & dates <= date_cutoff & !is.na(df[[col]])
    subset_rows = which(subset_idx)
    df_subset = df[subset_rows, col, drop = FALSE]
    
    # Build df_subset_plus_one with one additional row for the next earliest date after df_subset
    after_rows = which(!is.na(dates) & dates > date_cutoff & !is.na(df[[col]]))
    has_plus_one = length(after_rows) > 0
    
    if (has_plus_one) {
      next_earliest_row = after_rows[which.min(dates[after_rows])]
      plus_one_rows = sort(c(subset_rows, next_earliest_row))
      df_subset_plus_one = df[plus_one_rows, col, drop = FALSE]
    } else {
      df_subset_plus_one = df_subset
    }
    
    variable_xts = xts(
      x = df_subset,
      order.by = dates[subset_rows]
    )
    
    is_stationary = check_stationarity(variable_xts)
    
    if (!is_stationary) {
      # [EVAN] Evaluating based on df_subset, as that is the set of values we care about.
      use_growth_rate = col %in% unique(c(growth_rate_columns))
      if (use_growth_rate) {
        new_col_name = paste0(col, "_growth_rate")
        transformed_vals = if (has_plus_one) {
          diff(log(df_subset_plus_one[[col]]))
        } else {
          c(NA, diff(log(df_subset[[col]])))
        }
      } else {
        # Forced to first difference or contains zero/negative values: convert to first difference
        new_col_name = paste0(col, "_first_difference")
        transformed_vals = if (has_plus_one) {
          diff(df_subset_plus_one[[col]])
        } else {
          c(NA, diff(df_subset[[col]]))
        }
      }  
      # Update df_subset and write the differenced values back to df
      df_subset[[col]] = transformed_vals
      df[[col]] = NA_real_
      df[subset_rows, col] = df_subset[[col]]
      names(df)[names(df) == col] = new_col_name
        
      # Track the new name if the dependent variable was transformed
      if (col == dependent_variable) {
        updated_dependent_variable = new_col_name
      }
    }
  }
  
  return(list(
    df = adjust_recent_year_zero_lags(df),
    dependent_variable = updated_dependent_variable
  ))
}