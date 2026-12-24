from __future__ import annotations

import csv
import json
import os
import time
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
        if iter(source) is source:
            raise TypeError("source is one-shot; wrap it in Replayable")
        self.source, self.fn = source, fn

    def __iter__(self):
        for item in self.source:
            yield Record(item, self.fn(item))


class LLMFunction:
    def __init__(
        self,
        prompt,
        parse=str,
        models=(),
        client=None,
        base_url=None,
        api_key_env="GEMINI_API_KEY",
        temperature=0,
        max_tokens=150,
        retry_wait=2,
    ):
        self.prompt, self.parse, self.models = prompt, parse, list(models)
        self.client, self.base_url, self.api_key_env = client, base_url, api_key_env
        self.temperature, self.max_tokens = temperature, max_tokens
        self.retry_wait = retry_wait

    def __call__(self, item):
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=os.environ[self.api_key_env], base_url=self.base_url
            )
        last_error = None
        for model in self.models:
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": self.prompt},
                        {"role": "user", "content": str(item)},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return self.parse((response.choices[0].message.content or "").strip())
            except Exception as error:
                last_error = error
                print(f"  [note] {model} failed ({type(error).__name__})")
                time.sleep(self.retry_wait)
        raise RuntimeError("All models failed") from last_error

    def __deepcopy__(self, memo):
        return self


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
