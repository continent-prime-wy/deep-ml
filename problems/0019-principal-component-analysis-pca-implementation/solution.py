import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    # Your code here
    data = np.asarray(data, dtype=float)
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0, ddof=0)
    std_safe = np.where(std == 0, 1.0, std)
    Z = (data - mean) / std_safe

    n = Z.shape[0]
    cov = (Z.T @ Z) / n
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    components = eigenvectors[:, :k].copy()

    for i in range(k):
        col = components[:, i]
        nz_idx = np.where(np.abs(col) > 1e-10)[0]
        if len(nz_idx) > 0 and col[nz_idx[0]]< 0:
            components[:, i] = -col

    return np.round(components, 4)

