import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    return sum(r in relevant for r in top) / len(top) if top else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    return next((1.0 / i for i, r in enumerate(retrieved, start=1) if r in relevant), 0.0)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    def dcg(items):
        return sum((r in relevant) / math.log2(i + 1) for i, r in enumerate(items[:k], start=1))

    ideal = dcg(list(relevant) + [r for r in retrieved if r not in relevant])
    return dcg(retrieved) / ideal if ideal else 0.0
