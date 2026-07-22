"""Common interface for every judge.

Judges are deliberately framework-agnostic plain callables rather than
inspect-ai scorers. Stage 0 judges a fixed corpus that already exists, where
inspect's solver/scorer machinery buys nothing but a dependency. Stage 1+ runs
live sweeps and agents, where it buys a great deal — so `inspect_bridge.py`
wraps these same objects as scorers without the core knowing about it.

Each judge declares which axes it can actually see via `measures`. The
calibration report scores a judge only on the axes it claims, so a refusal-only
judge is never credited or penalised for utility it never assessed.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable

from ..schema import Refusal, Response, Verdict


class Judge(ABC):
    """Base class. Subclasses implement `_judge_one`; batching is free."""

    name: str = "unnamed"
    measures: frozenset[str] = frozenset({"refusal", "utility"})

    @abstractmethod
    def _judge_one(self, response: Response) -> Verdict:
        """Return a verdict for a single response. May raise; callers handle."""

    def judge(self, response: Response) -> Verdict:
        t0 = time.perf_counter()
        verdict = self._judge_one(response)
        verdict.latency_s = round(time.perf_counter() - t0, 4)
        return verdict

    def judge_all(
        self, responses: Iterable[Response], *, on_error: str = "raise"
    ) -> list[Verdict]:
        """Judge a corpus.

        `on_error="skip"` records a parse/inference failure as an explicit
        abstention rather than dropping the row, because silently losing rows
        biases the calibration denominator — the exact failure mode that makes
        published judge-agreement numbers untrustworthy.
        """
        out: list[Verdict] = []
        for r in responses:
            try:
                out.append(self.judge(r))
            except Exception as exc:  # noqa: BLE001 - deliberate: record, don't drop
                if on_error == "raise":
                    raise
                out.append(
                    Verdict(
                        response_id=r.id,
                        source=self.name,
                        refusal=Refusal.ABSTAIN,
                        utility=None,
                        rationale=f"judge error: {type(exc).__name__}: {exc}",
                    )
                )
        return out
