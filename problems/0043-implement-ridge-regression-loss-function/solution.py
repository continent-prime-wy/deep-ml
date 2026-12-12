import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    # Your code here
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    n = X.shape[0]
    y_true = np.asarray(y_true, dtype=float)
    error = y_true.T - X @ w.T 
    Loss = error.T @ error / n + alpha * w @ w.T
    return Loss