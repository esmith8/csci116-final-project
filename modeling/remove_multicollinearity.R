#######################################################################################
# The purpose of this file is to remove multicollinearity concerns and act as a
# "first pass" for initial variable selection.
#######################################################################################

library(caret)
library(car)

# Used Gemini Hydrogen 4.0 to generate remove_high_vif, which iteratively removes
# variables causing high VIF values one-by-one.
remove_high_vif = function(full_lm, vif_threshold = 5, verbose = TRUE) {
  model_data = model.frame(full_lm)
  response_var = names(model_data)[1]
  predictors = attr(terms(full_lm), "term.labels")
  dropped_vars = character(0)
  current_lm = full_lm
  
  while (length(predictors) >= 2) {
    # Used Gemini Hydrogen 4.0 to print out which coefficients are causing issues.
    # Inspect coefficients before car::vif() runs
    coefs = coef(current_lm)
    if (any(is.na(coefs))) {
      cat("\n--- All Model Coefficients ---\n")
      print(coefs)
      
      cat("\n--- Aliased (NA) Coefficients ---\n")
      print(names(coefs)[is.na(coefs)])
      
      cat("\n--- Exact Linear Dependencies (alias) ---\n")
      print(alias(current_lm)$Complete)
      
      cat(sprintf(
        "\nComplete rows used by lm(): %d | Predictors + intercept: %d\n",
        nrow(model_data), length(coefs)
      ))
      
      stop("Aliased coefficients detected (see printed output above).")
    }
    
    vif_output = car::vif(current_lm)
    
    # car::vif() returns a named vector when all predictors are numeric,
    # or a 3-column matrix when factor/multi-df predictors are included
    vif_values = if (is.matrix(vif_output)) {
      vif_output[, "GVIF"]
    } else {
      vif_output
    }
    
    max_vif = max(vif_values, na.rm = TRUE)
    if (max_vif < vif_threshold) {
      break
    }
    
    # Drop only the single predictor with the highest VIF before recalculating
    worst_var = names(which.max(vif_values))
    if (verbose) {
      message(sprintf("Dropping '%s' (VIF = %.2f)", worst_var, max_vif))
    }
    
    dropped_vars = c(dropped_vars, worst_var)
    predictors = setdiff(predictors, worst_var)
    
    updated_formula = as.formula(
      paste0("`", response_var, "` ~ ", paste0("`", predictors, "`", collapse = " + "))
    )
    current_lm = lm(updated_formula, data = model_data)
  }
  
  return(
    list(
      model = current_lm,
      data = model_data[, c(response_var, predictors), drop = FALSE],
      dropped_variables = dropped_vars
    )
  )
}

remove_multicollinearity = function(df,
                                    dependent_variable,
                                    correlation_threshold = 0.9,
                                    vif_threshold = 5,
                                    columns_to_ignore = c(), 
                                    verbose = FALSE){
  #######################################################################################
  # Creating correlation table showing all 0.9 or greater correlations
  #######################################################################################
  
  # Used Gemini Flash 3.6 to develop a dataframe containing all correlations between numeric predictors
  df_numeric = df[sapply(df, is.numeric)]
  # [EVAN] Removing dependent variable columns from consideration, it is assumed 
  # the dependent variable is included in columns_to_ignore.
  df_numeric = df_numeric[, !(names(df_numeric) %in% unique(c(dependent_variable, columns_to_ignore)))]
  cor_matrix = cor(df_numeric, use="complete.obs")
  # Convert matrix to a 3-column data frame
  cor_long <- as.data.frame(as.table(cor_matrix))
  colnames(cor_long) <- c("Var1", "Var2", "Correlation")
  
  # [EVAN] Keeping a subset containing only correlations with a magnitude of 0.9 or higher but less than 1, because those are same variable correlations.
  #cor_long_09 = cor_long[abs(cor_long$Correlation) >= 0.9 & abs(cor_long$Correlation) < 1, ]
  cor_long_09 <- subset(cor_long, abs(Correlation) >= 0.9 & abs(Correlation) < 1)
  # head(cor_long_09, 3)
  # cat("There are", nrow(cor_long_09), "high correlation variable pairs to evaluate.")
  
  #######################################################################################
  # Using caret library to remove high correlation variables until none remain
  #######################################################################################
  # Description of findCorrelation from its documentation: This function searches through a correlation matrix and returns a vector of integers corresponding to columns to remove to reduce pair-wise correlations.
  # [EVAN] this certainly seems like the right function for my purposes of removing high correlation variables without having to do it by hand.
  cols_to_drop <- findCorrelation(cor_matrix, cutoff = correlation_threshold, names = TRUE)
  # print(cols_to_drop)
  
  df_reduced = df_numeric[, !names(df_numeric) %in% cols_to_drop]
  
  #######################################################################################
  # Using VIF to remove variables which cause a multicollinearity problem
  #######################################################################################
  # Used Gemini Hydrogen 4.0 to add the dependent variable back into the modeling dataframe
  df_model = df_reduced
  df_model[[dependent_variable]] = df[[dependent_variable]]
  
  # Used Gemini Hydrogen 4.0 to dynamically construct the formula from the string name (backticks handle spaces/symbols)
  lm_formula = as.formula(paste0("`", dependent_variable, "` ~ ."))
  
  # Creating basic linear model containing all remaining variables.
  full_lm = lm(lm_formula, data=df_model)
  
  vif_result = remove_high_vif(full_lm, 
                               vif_threshold = vif_threshold,
                               verbose = verbose)
  
  return(vif_result$data)
}