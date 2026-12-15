
from collections import Counter

def confusion_matrix(data):
    # Implement the function here
    counts = Counter((yt, yp) for yt, yp in data)
    TP = counts[(1, 1)]
    FN = counts[(1, 0)]
    FP = counts[(0, 1)]
    TN = counts[(0, 0)]
    return [[TP, FN], [FP, TN]]
