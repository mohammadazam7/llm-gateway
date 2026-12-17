"""One trace record per request, written as JSON lines.

A record says which team asked, whether the answer came from the cache, which
providers were tried with their outcome and time, the final cost, and why a
request failed. JSON lines are easy to grep, load into DuckDB or ship to a log
system; an OpenTelemetry exporter can be added on top later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Tracer:
    path: Path | None = None
    records: list[dict[str, Any]] = field(default_factory=list)

    def emit(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
