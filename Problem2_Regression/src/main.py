'''
This is the main file for the regression problem. It contains the code to train and evaluate the regression model using the provided dataset. The model is built using a linear regression algorithm and is evaluated using mean squared error (MSE) as the performance metric.
'''
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from preprocessing import load_dataset, prepare_features
from regression import fit_least_squares, predict
from evaluation import calculate_rmse, calculate_mae, calculate_r2, calculate_residuals

if '__main__' == __name__:

    # Load the dataset
    dataset_path = 'Data/Problem2_Dataset.csv'
    df = load_dataset(dataset_path)

    # Prepare features and target variable
    X, y = prepare_features(df)

    # Fit the linear regression model using least squares
    beta = fit_least_squares(X, y)

    # Make predictions on the training data
    y_pred = predict(X, beta)

    # Evaluate the model performance
    rmse = calculate_rmse(y, y_pred)
    mae = calculate_mae(y, y_pred)
    r2 = calculate_r2(y, y_pred)
    residuals = calculate_residuals(y, y_pred)

    # Print evaluation metrics
    print(f"RMSE: {rmse}")
    print(f"MAE: {mae}")
    print(f"R^2: {r2}")