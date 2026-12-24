"""Exact-match response cache.

Agents often send the same prompt more than once (retries, loops, repeated
tool descriptions). Caching by a hash of the model, messages and max_tokens
returns the earlier answer without paying for it again. Entries expire after
ttl_s, and the cache holds at most max_entries, dropping the least recently
used. A cache hit costs nothing, so it is not charged to the team's budget.

A request that asks for sampling (temperature above 0) is never cached: the
caller wants a fresh answer each time, and replaying one would hide that.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from llm_gateway.providers import ChatRequest, ChatResponse


def cache_key(request: ChatRequest) -> str:
    payload = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "messages": [[m.role, m.content] for m in request.messages],
    }
    blob = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


@dataclass
class ResponseCache:
    max_entries: int = 1024
    ttl_s: float = 300.0
    clock: Callable[[], float] = time.monotonic
    hits: int = 0
    misses: int = 0
    _items: OrderedDict[str, tuple[float, ChatResponse]] = field(
        default_factory=OrderedDict, repr=False
    )

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if self.ttl_s <= 0:
            raise ValueError("ttl_s must be positive")

    @staticmethod
    def cacheable(request: ChatRequest) -> bool:
        return request.temperature is None or request.temperature == 0

    def get(self, request: ChatRequest) -> ChatResponse | None:
        if not self.cacheable(request):
            return None
        key = cache_key(request)
        item = self._items.get(key)
        if item is None or self.clock() - item[0] >= self.ttl_s:
            if item is not None:
                del self._items[key]
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return item[1]

    def put(self, request: ChatRequest, response: ChatResponse) -> None:
        if not self.cacheable(request):
            return
        key = cache_key(request)
        self._items[key] = (self.clock(), response)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
