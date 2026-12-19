'''
Minimum Computational Verification for Linear Regression Implementations
'''
import numpy as np
from sklearn.linear_model import LinearRegression
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "Problem2_Regression" / "src"))
import regression as reg
import data as data_module

'''
1. This module contains functions for verifying the np.linalg.lstsq and sklearn.linear_model.LinearRegression implementations of linear regression. It includes functions to verify the correctness of the regression coefficients and the orthogonality of residuals.
'''
def verify_independent_solver(x_train, y_train):
    # Our implementation
    beta_hat, _, _, _ = reg.fit_least_squares(
        x_train, y_train
    )
    # Independent implementation
    sklearn_model = LinearRegression(fit_intercept=False)
    sklearn_model.fit(x_train, y_train)

    beta_sklearn = sklearn_model.coef_

    # Compare coefficients
    difference = np.max(
        np.abs(beta_hat - beta_sklearn)
    )
    print("Maximum coefficient difference:", difference)

    assert np.allclose(
        beta_hat,
        beta_sklearn,
        atol=1e-8
    )

    print("Independent solver verification PASSED")

'''
2. This function verifies the orthogonality of the residuals in a linear regression model.
'''
def verify_residual_orthogonality(X, y, beta_hat):

    residuals = y - X @ beta_hat

    orthogonality = X.T @ residuals

    max_error = np.max(np.abs(orthogonality))

    print("Maximum orthogonality error:", max_error)

    assert np.allclose(
        orthogonality,
        0,
        atol=1e-7
    )

    print("Residual orthogonality verification PASSED")

def verify_training_heldout_error(training_error, heldout_error):
    difference = {
        data_module.ERROR_ANALYSIS[i]: training_error[i] - heldout_error[i] for i in range(3)
    }
    return difference