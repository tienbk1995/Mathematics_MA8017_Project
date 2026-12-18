'''
This is the main file for the regression problem. It contains the code to train and evaluate the regression model using the provided dataset. The model is built using a linear regression algorithm and is evaluated using mean squared error (MSE) as the performance metric.
'''
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import preprocessing as prep
import regression as reg
import evaluation as eval

if '__main__' == __name__:

    # Load the dataset
    dataset_path = 'Data/Problem2_Dataset.csv'
    df = prep.load_dataset(dataset_path)

    # Prepare features and target variable
    X, y = prep.prepare_features(df)

    # Create the design matrix for linear regression
    X_design = prep.create_design_matrix(X)

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = prep.train_test_split(X_design, y, 
                                                             test_size=0.2, 
                                                             random_state=42)

    # Fit the linear regression model using least squares
    beta_hat, residuals, rank, singular_values = reg.fit_least_squares(X_train, y_train)

    # Predictions on training data
    y_train_pred = reg.predict(X_train, beta_hat)

    # Predictions on testing data
    y_test_pred = reg.predict(X_test, beta_hat)

    # Evaluate the model performance
    rmse = eval.calculate_rmse(y_test, y_test_pred)
    mae = eval.calculate_mae(y_test, y_test_pred)
    r2 = eval.calculate_r2(y_test, y_test_pred)
    residuals = eval.calculate_residuals(y_test, y_test_pred)

    # Print evaluation metrics
    print(f"RMSE: {rmse}")
    print(f"MAE: {mae}")
    print(f"R^2: {r2}")