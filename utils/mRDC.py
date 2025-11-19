# utils/mRDC.py
# Implementation of a rank-based distance correlation (an mRDC-style proxy).
# Note: this is a practical implementation suitable for small to medium n (n~few thousands).
# Complexity: O(n^2) due to pairwise distances.

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

def _center_distance_matrix(D):
    # D is (n,n) distance matrix
    n = D.shape[0]
    row_mean = D.mean(axis=1, keepdims=True)
    col_mean = D.mean(axis=0, keepdims=True)
    total_mean = D.mean()
    return D - row_mean - col_mean + total_mean

def distance_covariance(A, B):
    # A,B are (n,n) double-centered distance matrices
    n = A.shape[0]
    return np.sum(A * B) / (n * n)

def mrdc(X, Y):
    """
    Compute rank-based distance correlation between multivariate X and Y.
    X: (n, p) numpy
    Y: (n, q) numpy
    Returns value in [0,1]
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    n = X.shape[0]
    if n < 3:
        return 0.0
    # rank transform across rows for each column
    Xr = np.apply_along_axis(rankdata, 0, X).astype(float)
    Yr = np.apply_along_axis(rankdata, 0, Y).astype(float)
    # pairwise Euclidean distances
    Dx = squareform(pdist(Xr, metric='euclidean'))
    Dy = squareform(pdist(Yr, metric='euclidean'))
    Ax = _center_distance_matrix(Dx)
    Ay = _center_distance_matrix(Dy)
    dcov_xy = distance_covariance(Ax, Ay)
    dcov_xx = distance_covariance(Ax, Ax)
    dcov_yy = distance_covariance(Ay, Ay)
    denom = np.sqrt(dcov_xx * dcov_yy)
    if denom <= 0:
        return 0.0
    val = np.sqrt(dcov_xy / denom)
    # numerical stability
    if np.isnan(val):
        return 0.0
    return float(val)


