'''
Test app for the regression module.
Install pytest to run the tests.
Run the tests using the command:
pytest test_regression.py
'''
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import regression as reg

def test_predict():
    X = np.array([
        [1, 2],
        [1, 3]
    ])

    beta = np.array([10, 5])

    expected = np.array([20, 25])

    actual = reg.predict(X, beta)

    np.testing.assert_array_equal(actual, expected)

def test_fit_least_squares():
    # X = [[1, 1],
    #      [1, 2],
    #      [1, 3]]
    # Y = [3, 5, 7]
    # XB^=Y => B^ = [1, 2]

    X = np.array([
        [1, 1],
        [1, 2],
        [1, 3]
    ])

    y = np.array([3, 5, 7])

    expected_beta_hat = np.array([1, 2])

    beta_hat, residuals, rank, singular_values = reg.fit_least_squares(X, y)

    np.testing.assert_array_almost_equal(beta_hat, expected_beta_hat)

if __name__ == "__main__":
    test_fit_least_squares()
    test_predict()
