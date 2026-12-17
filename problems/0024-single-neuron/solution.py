import math
import numpy as np
def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    X = np.asarray(features, dtype=float)
    w = np.asarray(weights, dtype=float)
    y = np.asarray(labels, dtype=float)
    z = X @ w + bias
    z_clipped = np.clip(z, -500, 500)
    probabilities = 1.0 / (1.0 + np.exp(-z_clipped))
    mse = np.sum((probabilities - y) ** 2) / len(z)
    probabilities = [round(float(p), 4) for p in probabilities]
    mse = round(float(mse), 4)
    return probabilities, mse