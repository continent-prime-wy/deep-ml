import numpy as np

def shuffle_data(X, y, seed=None):
    # Your code here
    if seed is not None:
        np.random.seed(seed)

    # 2. 样本数 n = 行数
    n = X.shape[0]

    # 3. 生成 0..n-1 的随机排列
    idx = np.random.permutation(n)

    # 4. 用同一个排列同时打乱 X 的行和 y 的元素（花式索引）
    return X[idx], y[idx]