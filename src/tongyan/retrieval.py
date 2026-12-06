"""Hybrid retrieval over teacher exemplars: character-bigram BM25 and embedding cosine, fused by reciprocal rank."""

import math
import re
from collections import Counter

from . import session
from .config import models

K1, B, RRF_K = 1.2, 0.75, 60


def bigrams(text: str) -> list[str]:
    t = re.sub(r"\s+", "", text)
    return [t[i : i + 2] for i in range(len(t) - 1)] or [t]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def rank_positions(scores: list[float]) -> dict[int, int]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return {doc: pos for pos, doc in enumerate(order)}


class HybridRetriever:
    def __init__(self, exemplars: list[dict]):
        self.exemplars = exemplars
        self.docs = [bigrams(e["summary"] + e["child_text"]) for e in exemplars]
        self.df = Counter(g for d in self.docs for g in set(d))
        self.avg_len = sum(map(len, self.docs)) / len(self.docs)
        self.vectors = session.client().embed(models()["embedding"], [e["summary"] for e in exemplars])

    def bm25(self, query: str) -> list[float]:
        n, terms = len(self.docs), set(bigrams(query))
        scores = []
        for doc in self.docs:
            tf, score = Counter(doc), 0.0
            for g in terms:
                if g in tf:
                    idf = math.log(1 + (n - self.df[g] + 0.5) / (self.df[g] + 0.5))
                    score += idf * tf[g] * (K1 + 1) / (tf[g] + K1 * (1 - B + B * len(doc) / self.avg_len))
            scores.append(score)
        return scores

    def search(self, query: str, k: int = 2) -> list[dict]:
        q = session.client().embed(models()["embedding"], [query])[0]
        lexical = rank_positions(self.bm25(query))
        semantic = rank_positions([cosine(q, v) for v in self.vectors])
        fused = sorted(
            range(len(self.exemplars)), key=lambda i: -(1 / (RRF_K + lexical[i]) + 1 / (RRF_K + semantic[i]))
        )
        return [self.exemplars[i] for i in fused[:k]]
