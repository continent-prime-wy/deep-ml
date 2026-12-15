
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mean = np.mean(y_pred)
    error = y_true - y_pred
    SSR = np.sum(error ** 2)
    SST = np.sum((y_true - mean) ** 2)
    return float(1 - SSR / SST)