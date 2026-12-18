'''
This module contains functions for evaluating the performance of a regression model.
'''
import numpy as np

'''
Calculate residuals between true and predicted values.

Parameters:
y_act (np.ndarray): Actual target values.
y_pred (np.ndarray): Predicted target values.

Returns:
np.ndarray: Residuals.
'''
def calculate_residuals(y_act, y_pred):
    return y_act - y_pred

'''
Calculate Root Mean Squared Error (RMSE).

Parameters:
y_act (np.ndarray): Actual target values.
y_pred (np.ndarray): Predicted target values.

Returns:
float: RMSE.
'''
def calculate_rmse(y_act, y_pred):
    residuals = calculate_residuals(y_act, y_pred)
    return np.sqrt(np.mean(residuals ** 2))

'''
Calculate Mean Absolute Error (MAE).

Parameters:
y_act (np.ndarray): Actual target values.
y_pred (np.ndarray): Predicted target values.

Returns:
float: MAE.
'''
def calculate_mae(y_act, y_pred):
    residuals = calculate_residuals(y_act, y_pred)
    return np.mean(np.abs(residuals))

'''
Calculate R-squared (R^2) score.

Parameters:
y_act (np.ndarray): Actual target values.
y_pred (np.ndarray): Predicted target values.

Returns:
float: R^2 score.
'''
def calculate_r2(y_act, y_pred):
    ss_res = np.sum((y_act - y_pred) ** 2)
    ss_tot = np.sum((y_act - np.mean(y_act)) ** 2)
    return 1 - (ss_res / ss_tot)

