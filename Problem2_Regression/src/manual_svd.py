'''
Manual SVD Implementation for Linear Regression Verification
This module provides functions to compute the Singular Value Decomposition (SVD) of a matrix and use it for linear regression verification. 
It performs least squares regression using the SVD components from the SVD's implementation getting from Problem 1
Functions:
    manual_lstsq(U, S, V, y): Perform least squares regression using SVD components to compute regression coefficients.
'''
import numpy as np

def verify_orthonormality(U, V):
    '''
    Verify the orthonormality of matrices U and V.

    Args:
        U: 2D array, left singular vectors (columns)
        V: 2D array, right singular vectors (columns)
    
    Returns:
        None
    '''

    print("U orthonormality:")
    print(np.allclose(
        U.T @ U,
        np.eye(U.shape[1]),
        atol=1e-8
    ))

    print("\nV orthonormality:")
    print(np.allclose(
        V.T @ V,
        np.eye(V.shape[1]),
        atol=1e-8
    ))


def reconstruct_matrix(U, S, V):
    '''
    Reconstruct the original matrix from its SVD components.

    Args:
        U: 2D array, left singular vectors (columns)
        S: 1D array, singular values
        V: 2D array, right singular vectors (columns)

    Returns:
        X_reconstructed: 2D array, reconstructed matrix
    '''

    # Construct diagonal Sigma matrix
    Sigma = np.diag(S)

    # Reconstruct original matrix
    X_reconstructed = U @ Sigma @ V.T

    return X_reconstructed

def manual_lstsq(U, S, V, y):
    '''
    Perform least squares regression using SVD components and observed values to compute regression coefficients.
    This function try to solve: beta_hat = V * S^-1 * U^T * y, where:
    - U^T: Transpose of left singular vectors (rows)
    - S^-1: Pseudoinverse of singular values (1D array)
    - V: Right singular vectors (columns)
    - y: Observed values

    Args:
        U: 2D array, left singular vectors (columns)
        S: 1D array, singular values
        V: 2D array, right singular vectors (columns)
        y: 1D array, observed values

    Returns:
        beta: 1D array, regression coefficients
    '''
    # Ensure y is a one-dimensional array
    y = np.asarray(y).reshape(-1)

    # Step 1: Project y onto the left singular vectors
    projected = U.T @ y

    # Step 2: Divide by singular values, which is equivalent to multiplying by the pseudoinverse of S
    scaled = projected / S

    # Step 3: Calculate regression coefficients
    beta = V @ scaled

    return beta
