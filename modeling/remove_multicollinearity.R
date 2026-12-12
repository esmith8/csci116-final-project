#######################################################################################
# The purpose of this file is to remove multicollinearity concerns and act as a
# "first pass" for initial variable selection.
#######################################################################################

library(caret)
library(car)
library(glmnet)
library(olsrr)

remove_multicollinearity = function(df,
                                    dependent_variable,
                                    correlation_threshold = 0.9,
                                    vif_threshold = 5,
                                    alpha = 0.7,
                                    columns_to_ignore = c(), 
                                    verbose = FALSE,
                                    model_selection = "none"){
  #######################################################################################
  # Creating correlation table showing all 0.9 or greater correlations
  #######################################################################################
  
  # Used Gemini Flash 3.6 to develop a dataframe containing all correlations between numeric predictors
  df_numeric = df[sapply(df, is.numeric)]
  # [EVAN] Removing dependent variable columns from consideration, it is assumed 
  # the dependent variable is included in columns_to_ignore.
  df_numeric = df_numeric[, !(names(df_numeric) %in% unique(c(dependent_variable, columns_to_ignore)))]
  
  # Used Gemini Hydrogen 4.0 to find columns with zero standard deviation, as they caused issues and shouldn't be
  # used given that they contained the same value throughout the entirety of the complete dataset.
  df_complete <- df_numeric[complete.cases(df_numeric), , drop = FALSE]
  
  zero_sd_cols <- names(df_complete)[sapply(df_complete, function(x) length(unique(x)) <= 1)]
  cat("Columns with zero standard deviation in complete rows:\n")
  print(zero_sd_cols)
  
  df_numeric = df_numeric[, !(names(df_numeric) %in% unique(zero_sd_cols))]
  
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
  
  if (model_selection == "none"){
    final_df = df[, unique(c("date", dependent_variable, names(df_reduced))), drop = FALSE]
  }
  # Section written using Gemini Hydrogen 4.0
  if (model_selection %in% c("elastic", "elastic_stepwise")){
    #######################################################################################
    # Using Elastic Net to select the "best" initial set of variables
    #######################################################################################
    # Evaluating VIF wasn't working because there were more predictors than complete quarters,
    # so I am using Elastic Net as a proxy to function as my initial variable selection.
    # Prepare complete-case predictor matrix X and response vector y
    X_raw <- as.matrix(df_reduced[, !names(df_reduced) %in% dependent_variable, drop = FALSE])
    y_raw <- df[[dependent_variable]]
    
    # Keep only complete rows across both X and y for cv.glmnet()
    valid_rows <- complete.cases(X_raw, y_raw)
    X <- X_raw[valid_rows, , drop = FALSE]
    y <- y_raw[valid_rows]
    
    set.seed(123)
    # Use alpha = 1 for pure Lasso, or e.g. alpha = 0.8 for sparse Elastic Net
    cv_fit <- cv.glmnet(X, y, alpha = alpha, standardize = TRUE)
    
    # Extract non-zero coefficients (use s = "lambda.1se" for an even stricter, sparser subset)
    coefs <- coef(cv_fit, s = "lambda.1se")
    selected_vars <- rownames(coefs)[as.numeric(coefs) != 0]
    selected_vars <- setdiff(selected_vars, "(Intercept)")
    
    final_df = df[, unique(c("date", dependent_variable, selected_vars)), drop = FALSE]
    
    #######################################################################################
    # 2. Optional stepwise refinement via olsrr (falls back to Elastic Net on warnings)
    #######################################################################################
    # Used Gemini Hydrogen 4.0 to write elastic_stepwise version.
    if (model_selection == "elastic_stepwise" && length(selected_vars) > 1) {
      final_df <- tryCatch(
        {
          step_data <- df[, c(dependent_variable, selected_vars), drop = FALSE]
          step_data <- step_data[complete.cases(step_data), , drop = FALSE]
          
          # Ensure enough residual degrees of freedom for OLS and olsrr assumption checks
          if (nrow(step_data) <= length(selected_vars) + 3) {
            stop("Insufficient complete rows for olsrr stepwise selection.")
          }
          
          step_formula <- reformulate(termlabels = selected_vars, response = dependent_variable)
          full_lm <- lm(step_formula, data = step_data)
          
          if (any(is.na(coef(full_lm)))) {
            stop("Rank-deficient OLS fit prior to stepwise selection.")
          }
          
          step_fit <- olsrr::ols_step_both_p(full_lm)
          
          # Extract surviving predictors from the final fitted model (compatible across olsrr versions)
          step_vars <- setdiff(names(coef(step_fit$model)), "(Intercept)")
          step_vars <- gsub("`", "", step_vars)
          step_vars <- intersect(selected_vars, step_vars)
          
          df[, unique(c("date", dependent_variable, step_vars)), drop = FALSE]
        },
        warning = function(w) {
          message(sprintf(
            "olsrr warning for %s (%s) — falling back to Elastic Net: %s",
            dependent_variable, conditionMessage(w), paste(selected_vars, collapse = ", ")
          ))
          final_df
        },
        error = function(e) {
          message(sprintf(
            "olsrr error for %s (%s) — falling back to Elastic Net.",
            dependent_variable, conditionMessage(e)
          ))
          final_df
        }
      )
    }
  } 
  
  return(final_df)
}