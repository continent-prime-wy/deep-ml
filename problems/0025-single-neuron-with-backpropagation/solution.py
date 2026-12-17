import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    X = np.asarray(features, dtype=float)
    w = np.asarray(initial_weights, dtype=float)
    y = np.asarray(labels , dtype=float)
    b = float(initial_bias)
    n = X.shape[0]
    mse_values = []
    for _ in range(epochs):
        z = X @ w + b
        z_clipped = np.clip(z, -500, 500)
        p = 1.0 / (1.0 + np.exp(-z_clipped))
        mse = np.mean((p - y) ** 2)
        mse_values.append(round(float(mse), 4))
        delta = (p - y) * p * (1.0 - p)
        dw = 2.0 / n * X.T @ delta
        db = 2.0 / n * np.sum(delta)
        w = w - learning_rate * dw
        b = b - learning_rate * db

    updated_weights = np.round(w, 4)
    updated_bias = np.round(float(b), 4)
    return updated_weights, updated_bias, mse_values