'''
This module contains functions for preprocessing the dataset for regression analysis:
1. Loading the dataset from a CSV file.
2. Predictor and target variable selection.
3. Missing value handling.
4. Design matrix construction, including intercept
'''
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Dataset columns for regression analysis
FEATURE_COLUMNS = [
    "CRIM",
    "ZN",
    "INDUS",
    "CHAS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "LSTAT"
]

TARGET_COLUMN = "target"

"""
Load the dataset from a CSV file.

Parameters:
file_path (str): The path to the CSV file. eg': 'Data/Problem2_Dataset.csv'

Returns:
pd.DataFrame: The loaded dataset as a pandas DataFrame.
"""
def load_dataset(file_path):
    dataFrame = pd.read_csv(file_path)
    return dataFrame

"""
Prepare the predictor variables (features) from the dataset.

Parameters:
    df (pd.DataFrame): Original dataset.

Returns:
    X (np.ndarray): Predictor matrix.
    y (np.ndarray): Target vector.
"""
def prepare_features(df):
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    
    # Select predictor variables (features)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
    return X, y

"""
Create the design matrix for the regression analysis.

Parameters:
X: np.ndarray: Predictor matrix.

Returns:
X_Design (np.ndarray): Design matrix with an intercept term.
"""
def create_design_matrix(X):
    intercept = np.ones((X.shape[0], 1))
    X_Design = np.column_stack((intercept, X))
    return X_Design

"""
Split the data into training and testing sets.

Parameters:
X (np.ndarray): Predictor matrix.
y (np.ndarray): Target vector.
test_size (float): The proportion of the dataset to include in the test split.
random_state (int): The seed used by the random number generator, for reproducibility.

Returns:
X_train, X_test, y_train, y_test: The split datasets.

Data is split into training and testing sets using the specified test size and random state for reproducibility.
For example, if test_size=0.2, 20% of the data will be used for testing and 80% for training.
80%: Data used for calculating the regression coefficients (beta) using the least squares method.
20%: Data used for calculating the predicted values (y_pred) and evaluating the model performance using metrics such as RMSE, MAE, and R^2.
"""
def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )