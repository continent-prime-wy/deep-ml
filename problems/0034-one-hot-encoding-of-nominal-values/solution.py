import numpy as np

def to_categorical(x, n_col=None):
    # Your code here
    x = np.asarray(x, dtype=int)
    if n_col is None:
        n_col = int(x.max()) + 1
    out = np.zeros((x.shape[0], n_col), dtype=float)
    out[np.arange(x.shape[0]), x] = 1.0
    return out