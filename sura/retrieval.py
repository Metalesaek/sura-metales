"""Retrieval baseline: accepted claims are stored as text and retrieved at question time; the model's
weights never change. BM25 over the stored claim sentences, top-k put in front of the question."""
from __future__ import annotations

import math
import re
from collections import Counter


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class ClaimMemory:
    """Stored claims (one per distinct (uid, value)) with a BM25 index built on first use."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.claims, self._index = k1, b, {}, None

    def add(self, claims) -> None:
        for c in claims:
            self.claims.setdefault((c.uid, c.target), c)
        self._index = None

    def __len__(self) -> int:
        return len(self.claims)

    def _build(self):
        docs = [c.sentence for c in self.claims.values()]
        tfs = [Counter(_tokens(d)) for d in docs]
        lens = [sum(tf.values()) for tf in tfs]
        df = Counter(w for tf in tfs for w in tf)
        n = len(docs)
        idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        post: dict[str, list[tuple[int, int]]] = {}
        for i, tf in enumerate(tfs):
            for w, f in tf.items():
                post.setdefault(w, []).append((i, f))
        self._index = (docs, lens, sum(lens) / max(n, 1), idf, post, {})

    def retrieve(self, query: str, k: int) -> list[str]:
        """The k stored sentences that match `query` best, best last (nearest to the question)."""
        if not self.claims:
            return []
        if self._index is None:
            self._build()
        docs, lens, avg, idf, post, cache = self._index
        if (query, k) not in cache:
            score: dict[int, float] = {}
            for w in set(_tokens(query)):
                for i, f in post.get(w, ()):
                    score[i] = score.get(i, 0.0) + idf[w] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * lens[i] / avg))
            top = sorted(score, key=lambda i: (-score[i], i))[:k]
            cache[(query, k)] = [docs[i] for i in reversed(top)]
        return cache[(query, k)]


class RetrievalStudent:
    """The frozen student answering with retrieved claims in its context. Exposes the scoring calls
    that metrics.evaluate / evaluate_open use."""

    def __init__(self, student, memory: ClaimMemory, k: int = 3):
        self.student, self.memory, self.k = student, memory, k

    def _with_context(self, prompt: str) -> str:
        found = self.memory.retrieve(prompt, self.k)
        return ("Known facts:\n" + "\n".join(found) + "\n\n" + prompt) if found else prompt

    def mean_nll(self, prompts, targets, batch_size: int, adapter: bool = True):
        return self.student.mean_nll([self._with_context(p) for p in prompts], targets, batch_size, adapter)

    def prefers(self, prompts, a_targets, b_targets, batch_size: int):
        return self.mean_nll(prompts, a_targets, batch_size) < self.mean_nll(prompts, b_targets, batch_size)

    def answer(self, prompt: str, max_new_tokens: int = 8) -> str:
        return self.student.answer(self._with_context(prompt), max_new_tokens)
