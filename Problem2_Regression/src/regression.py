'''
This module contains functions for performing linear regression using the least squares method.
'''

import numpy as np

"""
Estimate regression coefficients using least squares.
A library-based least-squares solver np.linalg.lstsq is used.
It uses an SVD-based LAPACK routine to compute the least-squares solution. 
This approach avoids explicitly forming and inverting (X^TX), 
reducing potential numerical instability, 
particularly when the design matrix is ill-conditioned.

Parameters:
X (np.ndarray): Design matrix.
y (np.ndarray): Target vector.

Returns:
np.ndarray: Estimated regression coefficients.
np.ndarray: Residuals.
np.ndarray: Rank of the matrix X.
np.ndarray: Singular values of the matrix X.
"""
def fit_least_squares(X, y):
    beta_hat, residuals, rank, singular_values = np.linalg.lstsq(
        X, y, rcond=None
    )
    return beta_hat, residuals, rank, singular_values 
"""
Calculate predicted target values.

Parameters:
X (np.ndarray): Design matrix.
beta (np.ndarray): Estimated regression coefficients.

Returns:
np.ndarray: Predicted target values.
"""
def predict(X, beta):
    y_pred = np.dot(X, beta)
    return y_pred