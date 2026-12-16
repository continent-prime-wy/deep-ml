import math

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    if not scores:
        return []
    max_scores = max(scores)
    exp_scores = [math.exp(s - max_scores) for s in scores]
    total = sum(exp_scores)
    return [round(e / total, 4) for e in exp_scores]
    