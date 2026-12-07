import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here
    data = np.asarray(data, dtype=float)
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0, ddof=0)
    std_safe = np.where(std == 0, 1.0, std)
    standardized_data = np.round((data - mean) / std_safe, 4)

    col_min = np.min(data, axis=0)
    col_max = np.max(data, axis=0)
    col_range = col_max - col_min
    range_safe = np.where(col_range == 0, 1.0, col_range)
    normalized_data = np.round((data - col_min) / range_safe, 4)
    return standardized_data, normalized_data