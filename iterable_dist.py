from __future__ import annotations

from itertools import islice

import numpy as np
from skagent.distributions import Distribution


class IterableDistribution(Distribution):
    def __init__(self, source, value=None, on_end="wrap", rng=None):
        super().__init__(rng=rng)
        if iter(source) is source:
            raise TypeError("source is one-shot; wrap it in Replayable")
        if on_end not in ("wrap", "raise"):
            raise ValueError("on_end must be 'wrap' or 'raise'")
        self.source = source
        self.value = value
        self.on_end = on_end
        self.index = 0
        self.history: list = []
        self._iterator = None
        self._position = 0

    def _next_item(self):
        try:
            return self._read()
        except Exception:
            self._iterator = None
            raise

    def _read(self):
        if self._iterator is None:
            self._iterator = iter(self.source)
            next(islice(self._iterator, self._position, self._position), None)
        for _ in range(2):
            for item in self._iterator:
                self._position += 1
                return item
            if self._position == 0:
                raise ValueError("source is empty")
            if self.on_end == "raise":
                break
            self._iterator, self._position = iter(self.source), 0
        raise RuntimeError(f"data ran out after {self.index} draws")

    def draw(self, n: int = 1) -> np.ndarray:
        item = self._next_item()
        self._record(item)
        self.index += 1
        return np.full(n, item if self.value is None else self.value(item))

    def _record(self, item):
        self.history.append(item)

    def reset(self) -> None:
        self.index = self._position = 0
        self._iterator = None
        self.history.clear()

    def __getstate__(self):
        return {**self.__dict__, "_iterator": None}

    def mean(self):
        return float("nan")

    def std(self):
        return float("nan")

    def discretize(self, **kwargs):
        raise NotImplementedError("data-driven draws cannot be discretized")
