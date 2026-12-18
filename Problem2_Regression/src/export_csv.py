"""
Export results to a CSV file.
"""
import csv
import pandas as pd
import os
import data as data_module

def export_evaluation_csv(results, filename):
    error_analysis_columns = data_module.ERROR_ANALYSIS
    evaluation_df = pd.DataFrame({
            "Error Analysis": error_analysis_columns, 
            "Results": results
        })
    evaluation_df.to_csv(filename, index=False)
    print(f"Evaluation results exported successfully to {filename}")

def export_coefficients_csv(beta_hat, filename):
    # Feature names, including intercept
    coefficient_names = ["INTERCEPT"] + data_module.FEATURE_COLUMNS

    # Create coefficient table
    coefficient_table = pd.DataFrame({
        "Feature": coefficient_names,
        "Coefficient": beta_hat
    })

    # Export to CSV
    coefficient_table.to_csv(
        filename,
        index=False
    )

    print(f"Coefficient table exported successfully to {filename}")

def export_predictions_csv(y_train, y_train_pred, y_test, y_test_pred,
                           train_residuals, test_residuals, 
                           filename):
    # Training predictions
    train_results = pd.DataFrame({
        "Dataset": "Training",
        "Actual_Price": y_train,
        "Predicted_Price": y_train_pred,
        "Residual": train_residuals
    })

    # Test predictions
    test_results = pd.DataFrame({
        "Dataset": "Test",
        "Actual_Price": y_test,
        "Predicted_Price": y_test_pred,
        "Residual": test_residuals
    })

    # Combine both datasets
    prediction_results = pd.concat(
        [train_results, test_results],
        ignore_index=True
    )

    # Export to CSV
    prediction_results.to_csv(
        filename,
        index=False
    )

    print(f"Prediction results exported successfully to {filename}")