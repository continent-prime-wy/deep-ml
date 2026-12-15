
import numpy as np

def rmse(y_true, y_pred):
    # Write your code here
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    n = y_true.size
    if n == 0:
        raise ValueError("Input arrays must not be empty")
    mse = np.sum((y_true - y_pred) ** 2) / n
    rmse_res = np.sqrt(mse)
    return round(rmse_res,3)
