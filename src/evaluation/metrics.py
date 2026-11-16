import numpy as np


def precision_at_k(recommended, relevant, k=10):

    recommended = recommended[:k]

    if k <= 0:
        return 0.0

    hits = len(set(recommended) & relevant)

    return hits / k


def recall_at_k(recommended, relevant, k=10):

    if not relevant or k <= 0:
        return 0.0

    hits = len(set(recommended[:k]) & relevant)

    return hits / len(relevant)


def f1_at_k(precision, recall):

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def ndcg_at_k(recommended, relevant, k=10):

    recommended = recommended[:k]

    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, item in enumerate(recommended)
        if item in relevant
    )

    ideal_length = min(len(relevant), k)

    idcg = sum(
        1.0 / np.log2(rank + 2)
        for rank in range(ideal_length)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg
