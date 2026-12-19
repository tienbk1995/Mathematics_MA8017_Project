'''
This is the main file for the regression problem. It contains the code to train and evaluate the regression model using the provided dataset. The model is built using a linear regression algorithm and is evaluated using mean squared error (MSE) as the performance metric.
'''
import os
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[2] / "Verification"))
import verify_regression as verify
import preprocessing as prep
import regression as reg
import evaluation as eval
import export_csv as exp
import data as data_module
import plotting as plot

if '__main__' == __name__:

    # Load the dataset
    dataset_path = 'Data/Problem2_Dataset.csv'
    df = prep.load_dataset(dataset_path)

    # Prepare features and target variable
    X, y = prep.prepare_features(df, data_module.FEATURE_COLUMNS, data_module.TARGET_COLUMN)

    # Create the design matrix for linear regression
    X_design = prep.create_design_matrix(X)

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = prep.train_test_split(X_design, y, 
                                                             test_size=0.2, 
                                                             random_state=42)

    # Fit the linear regression model using least squares
    beta_hat, residuals, rank, singular_values = reg.fit_least_squares(X_train, y_train)

    # Export the coefficients to a CSV file
    exp.export_coefficients_csv(beta_hat, 
                                'Problem2_Regression/' \
                                'results/metrics/regression_coefficients.csv')
    
    # Predictions on training data
    y_train_pred = reg.predict(X_train, beta_hat)

    # Predictions on testing data
    y_test_pred = reg.predict(X_test, beta_hat)

    # Calculate residuals for training and testing data
    train_residuals = eval.calculate_residuals(
        y_train, y_train_pred
    )

    test_residuals = eval.calculate_residuals(
        y_test, y_test_pred
    )

    # Export predictions to a CSV file
    exp.export_predictions_csv(y_train, y_train_pred,
                              y_test, y_test_pred,
                              train_residuals, test_residuals,
                              'Problem2_Regression/results/metrics/predictions.csv')

    plot.plot_residuals(test_residuals, y_test_pred)

    plot.plot_predictions(y_test, y_test_pred)

    # Evaluate the model performance
    # 1. Calculate evaluation metrics on the training set
    rmse_train = eval.calculate_rmse(y_train, y_train_pred)
    mae_train = eval.calculate_mae(y_train, y_train_pred)
    r2_train = eval.calculate_r2(y_train, y_train_pred)

    # 2. Calculate evaluation metrics on the test set
    rmse_test = eval.calculate_rmse(y_test, y_test_pred)
    mae_test = eval.calculate_mae(y_test, y_test_pred)
    r2_test = eval.calculate_r2(y_test, y_test_pred)

    # Contruct evaluation results array
    evaluation_results = np.array([rmse_train, mae_train, r2_train, rmse_test, mae_test, r2_test])

    # Export evaluation results to CSV
    exp.export_evaluation_csv(evaluation_results, 'Problem2_Regression/results/metrics/evaluation_metrics.csv')

    # 1. Verify the correctness of the regression coefficients and the orthogonality of residuals
    verify.verify_independent_solver(X_train, y_train)

    # 2. Verify the orthogonality of residuals
    verify.verify_residual_orthogonality(X_train, y_train, beta_hat)

    # 6. Verify that the training error is less than or equal to the held-out error
    error_diff = verify.verify_training_heldout_error(
        training_error=evaluation_results[:3],
        heldout_error=evaluation_results[3:],
    )
    print("Training error is less than or equal to held-out error:", error_diff)