'''
Minimal verification for our internal svd implementation (guided with some help
from AI). We verify its results for orthonomality (for U_np and V_t), verify
sigmas against numpy's svd and verify the reconstruction of S.
'''

import numpy as np

from Problem1_PCA_SVD.svd import svd

def verify_svd_U_and_V(S):
    U, E, Vt = svd(S)
    rank = len(E)
    assert np.allclose(U.T @ U, np.eye(rank))
    assert np.allclose(Vt @ Vt.T, np.eye(rank))


def verify_svd_against_np(S):
    _, E, _ = svd(S)
    _, E_np, _ = np.linalg.svd(S, full_matrices=False)
    rank = len(E)
    assert np.allclose(E, E_np[:rank])
    assert np.allclose(E_np[rank:], 0.0, atol=1e-9)


def verify_svd_reconstruction(S):
    U, E, Vt = svd(S)
    assert np.allclose(
        (U @ np.diag(E)) @ Vt,
        S,
    )


S = [[2, 2],
     [1, -1],
     [2, 2],
     [-1, 1]]

verify_svd_U_and_V(S)
verify_svd_against_np(S)
verify_svd_reconstruction(S)