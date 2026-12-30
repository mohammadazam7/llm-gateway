"""Per-team spending limits.

Each team has a cost limit in USD for a window (a day by default). Before a
request goes upstream the gateway checks the team's remaining budget against
an estimate; after the response it charges the actual cost. A request that
would exceed the budget is refused before any provider is called, so a
runaway agent cannot keep spending.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field


class BudgetExceeded(Exception):
    def __init__(self, team: str, spent: float, limit: float) -> None:
        super().__init__(f"team '{team}' has used ${spent:.4f} of its ${limit:.4f} budget")
        self.team = team
        self.spent = spent
        self.limit = limit


@dataclass
class Budgets:
    limits_usd: dict[str, float]
    window_s: float = 86_400.0
    default_limit_usd: float | None = None
    clock: Callable[[], float] = time.time
    _spent: dict[str, float] = field(default_factory=dict, repr=False)
    _window_start: dict[str, float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if any(v < 0 for v in self.limits_usd.values()):
            raise ValueError("budget limits cannot be negative")
        if self.default_limit_usd is not None and self.default_limit_usd < 0:
            raise ValueError("default_usd cannot be negative")
        if self.window_s <= 0:
            raise ValueError("window_s must be positive")

    def limit_for(self, team: str) -> float | None:
        return self.limits_usd.get(team, self.default_limit_usd)

    def spent(self, team: str) -> float:
        self._roll(team)
        return self._spent.get(team, 0.0)

    def check(self, team: str, estimate_usd: float) -> None:
        """Raise BudgetExceeded if the team is at its limit or the estimate would pass it."""
        limit = self.limit_for(team)
        if limit is None:
            return
        spent = self.spent(team)
        if spent >= limit or spent + estimate_usd > limit:
            raise BudgetExceeded(team, spent, limit)

    def charge(self, team: str, cost_usd: float) -> None:
        self._roll(team)
        self._spent[team] = self._spent.get(team, 0.0) + cost_usd

    def _roll(self, team: str) -> None:
        now = self.clock()
        start = self._window_start.setdefault(team, now)
        if now - start >= self.window_s:
            self._window_start[team] = now
            self._spent[team] = 0.0
