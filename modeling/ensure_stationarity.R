#######################################################################################
# The purpose of this file is to evaluate if a column is stationary or not.
# If a column is not stationary, it is replaced with the growth rate or first difference.
#######################################################################################

# The entire script below was generated using Gemini Hydrogen 4.0 after the original script had bugs with some edge cases (which are now fixed in this version).

library(urca)
library(dplyr)
library(xts)

# Because there are 0 values from first_difference due to the fact that some columns were based on annual values and the year isn't over,
# shift the values of that column further so the string of 0 values doesn't persist.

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

assign_forecast_lags = function(df, date_cutoff, exclude_cols = c("date"), date_col = "date") {
  if (!date_col %in% names(df)) {
    stop(paste("Column", date_col, "not found in dataframe."))
  }
  
  dates = as.Date(df[[date_col]])
  valid_date_idx = which(!is.na(dates))
  if (length(valid_date_idx) == 0) {
    return(df)
  }
  
  # Order chronologically (oldest to newest) so lagging shifts values forward in time
  ord = valid_date_idx[order(dates[valid_date_idx])]
  chron_dates = dates[ord]
  
  # Target 2026 Q4 - 2027 Q3 rows (fallback to rows after date_cutoff if none exist)
  target_chron_idx = which(chron_dates >= as.Date("2026-10-01") & chron_dates <= as.Date("2027-09-30"))
  if (length(target_chron_idx) == 0) {
    target_chron_idx = which(chron_dates > date_cutoff)
  }
  if (length(target_chron_idx) == 0) {
    return(df)
  }
  
  candidate_cols = setdiff(names(df), exclude_cols)
  
  for (col in candidate_cols) {
    if (!is.numeric(df[[col]])) {
      next
    }
    
    chron_vals = df[[col]][ord]
    
    # Skip if all 2026 Q4 - 2027 Q3 rows already have data or if column has no valid values
    if (!any(is.na(chron_vals[target_chron_idx])) || all(is.na(chron_vals))) {
      next
    }
    
    # Find the minimum additional lag k needed so every target row contains non-NA data
    max_possible_lag = min(target_chron_idx) - 1L
    if (max_possible_lag < 1L) {
      next
    }
    
    required_lag = NA_integer_
    for (k in seq_len(max_possible_lag)) {
      if (!any(is.na(chron_vals[target_chron_idx - k]))) {
        required_lag = k
        break
      }
    }
    
    if (is.na(required_lag)) {
      next
    }
    
    # Shift values forward by required_lag rows in chronological order
    n_chron = length(chron_vals)
    shifted_chron = c(rep(NA_real_, required_lag), chron_vals[1:(n_chron - required_lag)])
    df[[col]][ord] = shifted_chron
    
    # Reflect the updated lag amount in the column name
    if (grepl("_lag[0-9]+", col)) {
      current_lag = as.integer(sub(".*_lag([0-9]+).*", "\\1", col))
      new_lag = current_lag + required_lag
      new_col_name = sub("_lag[0-9]+", paste0("_lag", new_lag), col)
    } else if (grepl("_(first_difference|growth_rate)$", col)) {
      new_col_name = sub("_(first_difference|growth_rate)$", paste0("_lag", required_lag, "_\\1"), col)
    } else {
      new_col_name = paste0(col, "_lag", required_lag)
    }
    
    names(df)[names(df) == col] = new_col_name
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
  
  # This guard shouldn't be triggered, but this is just in case a constant series slips through and the test doesn't work. If the test doesn't work, consider the series to be stationary by default (used Gemini Hydrogen 4.0)
  if (is.na(test_statistic) || is.na(one_percent_critical_value)) {
    return(TRUE)
  }
  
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
  candidate_cols = setdiff(names(df), c("date", columns_to_ignore))
  
  for (col in candidate_cols) {
    # Evaluate stationarity using observations on or before date_cutoff
    subset_idx = !is.na(dates) & dates <= date_cutoff & !is.na(df[[col]])
    subset_rows = which(subset_idx)
    df_subset = df[subset_rows, col, drop = FALSE]
    
    variable_xts = xts(
      x = df_subset,
      order.by = dates[subset_rows]
    )
    
    is_stationary = check_stationarity(variable_xts)
    
    if (!is_stationary) {
      # Compute transformation across all chronological non-NA rows so existing
      # 2026 Q4 - 2027 Q3 values are transformed and preserved
      non_na_idx = which(!is.na(dates) & !is.na(df[[col]]))
      non_na_idx = non_na_idx[order(dates[non_na_idx])]
      vals = df[[col]][non_na_idx]
      
      use_growth_rate = col %in% unique(c(growth_rate_columns))
      if (use_growth_rate) {
        new_col_name = paste0(col, "_growth_rate")
        transformed_vals = c(NA_real_, diff(log(vals)))
      } else {
        # Forced to first difference or contains zero/negative values: convert to first difference
        new_col_name = paste0(col, "_first_difference")
        transformed_vals = c(NA_real_, diff(vals))
      }
      
      df[[col]] = NA_real_
      df[non_na_idx, col] = transformed_vals
      names(df)[names(df) == col] = new_col_name
      
      # Track the new name if the dependent variable was transformed
      if (col == dependent_variable) {
        updated_dependent_variable = new_col_name
      }
    }
  }
  
  df = adjust_recent_year_zero_lags(df)
  df = assign_forecast_lags(
    df = df,
    date_cutoff = date_cutoff,
    exclude_cols = unique(c("date", dependent_variable, updated_dependent_variable, columns_to_ignore))
  )
  
  return(list(
    df = df,
    dependent_variable = updated_dependent_variable
  ))
}