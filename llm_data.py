from __future__ import annotations

import csv
import json
import os
from typing import NamedTuple


class Record(NamedTuple):
    item: object
    output: object


class CSVColumn:
    def __init__(self, path, column):
        self.path, self.column = path, column

    def __iter__(self):
        with open(self.path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row[self.column].strip():
                    yield row[self.column].strip()


class LLMMap:
    def __init__(self, source, fn):
        self.source, self.fn = source, fn

    def __iter__(self):
        for item in self.source:
            yield Record(item, self.fn(item))


class Cached:
    def __init__(self, fn, path=None, tag=""):
        self.fn, self.path, self.tag = fn, path, tag
        self.store = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.store = json.load(f)

    def __call__(self, item):
        key = json.dumps([self.tag, item])
        if key not in self.store:
            self.store[key] = self.fn(item)
            if self.path:
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump(self.store, f)
        answer = self.store[key]
        return tuple(answer) if isinstance(answer, list) else answer

    def __deepcopy__(self, memo):
        return self


class Replayable:
    def __init__(self, stream):
        self._stream = iter(stream)
        self._seen = []

    def __iter__(self):
        i = 0
        while True:
            if i == len(self._seen):
                try:
                    self._seen.append(next(self._stream))
                except StopIteration:
                    return
            yield self._seen[i]
            i += 1

    def __deepcopy__(self, memo):
        return self
