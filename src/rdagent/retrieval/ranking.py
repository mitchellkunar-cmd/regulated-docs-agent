"""Ranking without sorting the whole corpus.

Every ranking in the project orders passages by score, best first, with ties broken by passage id so
runs repeat exactly. Sorting all N passages in Python for every question was the slowest step at
scale (about 0.3 s at 100,000 sections). `ranking` returns the same order lazily: the head comes from
a partial sort, and the full order is computed (in C, by numpy) only if a caller reads past the head.

The head is exact, ties included. Every passage scoring at least the head's lowest score is in it, in
full order, so the head is always a true prefix of the full order.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

import numpy as np

HEAD = 128


class LazyList(Sequence[int]):
    """A list of indices produced on demand from a generator and cached as it is read."""

    def __init__(self, items: Iterable[int], length: int | None = None) -> None:
        self._it: Iterator[int] = iter(items)
        self._seen: list[int] = []
        self._length = length
        self._done = False

    def _fill(self, n: int | None) -> None:
        while not self._done and (n is None or len(self._seen) < n):
            try:
                self._seen.append(next(self._it))
            except StopIteration:
                self._done = True
                self._length = len(self._seen)

    def __len__(self) -> int:
        if self._length is None:
            self._fill(None)
        return self._length  # type: ignore[return-value]

    def __getitem__(self, k):  # type: ignore[override]
        if isinstance(k, slice):
            if k.step not in (None, 1) or (k.start or 0) < 0 or (k.stop is not None and k.stop < 0):
                self._fill(None)
            else:
                self._fill(k.stop)
            return self._seen[k]
        if k < 0:
            self._fill(None)
        else:
            self._fill(k + 1)
        return self._seen[k]

    def __iter__(self) -> Iterator[int]:
        i = 0
        while True:
            if i >= len(self._seen):
                self._fill(i + 1)
                if i >= len(self._seen):
                    return
            yield self._seen[i]
            i += 1

    def tolist(self) -> list[int]:
        self._fill(None)
        return list(self._seen)


def tie_ranks(ids: Sequence[str]) -> np.ndarray:
    """Position of each id in sorted order: the tie-break key (Python string order, as before)."""
    order = sorted(range(len(ids)), key=ids.__getitem__)
    ranks = np.empty(len(ids), dtype=np.int64)
    ranks[order] = np.arange(len(ids))
    return ranks


def full_order(scores: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """All indices, best score first, ties by tie rank."""
    return np.lexsort((tie, -scores))


def ranking(scores: np.ndarray, tie: np.ndarray, head: int = HEAD) -> LazyList:
    """Indices best first, ties by tie rank, computed lazily (see the module docstring)."""
    scores = np.asarray(scores)
    n = len(scores)

    def gen() -> Iterator[int]:
        done = 0
        if n > 4 * head:
            kth = np.partition(scores, n - head)[n - head]  # the head-th best score
            cand = np.flatnonzero(scores >= kth)
            first = cand[np.lexsort((tie[cand], -scores[cand]))]
            yield from (int(i) for i in first)
            done = len(first)
        rest = full_order(scores, tie)[done:]
        yield from (int(i) for i in rest)

    return LazyList(gen(), n)
