import numpy as np

def svd(S: np.ndarray, tol=1e-10, max_iter=1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Computes the thin SVD of S (S = U E V_t), returning left-singular vectors (U),
    a 1D array of singular values (E), and right-singular vectors (V_t) in the steps
    below:
        1. Eliminate U by forming A = S_t * S.
        2. Extract eigenpairs (lambda, v) of A via power iteration and deflation.
        3. Compute singular values E = sqrt(lambda), drop values <= tol, and sort descending.
        4. Compute U directly via U = (S * V) * E^-1.
    '''
    S = np.asarray(S, dtype=float)
    _, M = S.shape
    A = S.T @ S
    
    lambdas = []
    V_cols = []
    A_rem = A.copy()

    for _ in range(M):
        v = eigen_power_iteration(A_rem, tol=tol, max_iter=max_iter )
        V_cols.append(v)
        lam = v @ (A_rem @ v)
        lambdas.append(lam)
        A_rem = A_rem - (lam * np.outer(v, v))

    lambdas = np.asarray(lambdas, dtype=float)
    sigmas = np.sqrt(np.maximum(lambdas, 0.0))
    V_cols = np.column_stack(V_cols)

    # Keep values bigger than the tolerated value
    keep = sigmas > tol
    sigmas = sigmas[keep]
    V_cols = V_cols[:, keep]
    
    # Sort sigmas and V_cols in descending order
    order = np.argsort(sigmas)[::-1]
    sigmas = sigmas[order]
    V_cols = V_cols[:, order]

    # Compute U = (S * V) * E^-1
    U_cols = (S @ V_cols) / sigmas
    
    return U_cols, sigmas, V_cols.T


def eigen_power_iteration(A: np.ndarray, tol=1e-10, max_iter=1000) -> np.ndarray:
    '''
    Finds the dominant unit eigenvector of matrix A (i.e. the direction
    stretched most by A); this is done by repeatedly multiplying a random
    unit vector V by A and normalizing it until the direction changes by
    less than the tolerated amount (tol) or we hit the max no of iterations
    '''
    M = A.shape[0]
    rng = np.random.default_rng()
    v = rng.standard_normal(M)
    v = v / np.sqrt(v @ v)
    i = 0
    while True:
        w = A @ v
        w_norm = np.sqrt(w @ w)
        if w_norm < tol:
            break
        v_next = w / w_norm
        diff = np.sqrt((v_next - v) @ (v_next - v))
        v = v_next
        i += 1
        if diff < tol or i >= max_iter:
            break
    return v
