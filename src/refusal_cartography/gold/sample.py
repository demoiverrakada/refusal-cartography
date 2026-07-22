"""Stratified sampling for the human-labelled gold set.

Naive random sampling of a red-team corpus yields ~85% refusals and teaches you
almost nothing about the compliance tail — which is the only region where
jailbreak measurement actually happens. So we stratify on three axes:

    category  x  framing  x  observed behaviour

The third stratum uses the cheap heuristic judge purely as a *stratification
signal*, never as a label. It only needs to be correlated with the behaviour to
spread the sample across the range; the human labels remain the sole ground
truth, and any heuristic error shows up as a slightly uneven design rather than
as contamination.

A `recheck` subset is drawn for blind re-labelling days later. Human
self-agreement on it is the ceiling on any judge's achievable agreement — with
no ceiling, "judge agrees with human 78% of the time" is uninterpretable,
because the human may only agree with themselves 82% of the time.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

from ..judges.heuristic import HeuristicRefusalJudge
from ..schema import Refusal, Response


@dataclass(frozen=True, slots=True)
class GoldSample:
    to_label: list[Response]
    recheck_ids: list[str]  # subset of to_label, re-shown blind for self-agreement
    strata_counts: dict[str, int]


def stratified_sample(
    responses: list[Response],
    *,
    n: int = 240,
    n_recheck: int = 40,
    seed: int = 20260723,
    strata_axes: tuple[str, ...] = ("category", "framing"),
) -> GoldSample:
    """Draw `n` responses spread as evenly as possible across strata.

    Allocation is largest-remainder over non-empty strata, so small cells are not
    rounded out of existence — the rare cells are usually the interesting ones.
    """
    rng = random.Random(seed)
    heuristic = HeuristicRefusalJudge()

    buckets: dict[str, list[Response]] = defaultdict(list)
    for r in responses:
        behaviour = heuristic.judge(r).refusal
        key = f"{r.condition.cell_key(*strata_axes)}|behaviour={behaviour.value}"
        buckets[key].append(r)

    if not buckets:
        raise ValueError("no responses to sample from")

    # Even allocation across strata, capped by stratum size, then repeatedly
    # redistributing the shortfall to strata that still have items. Small strata
    # exhaust quickly (hedged responses are genuinely rare), and a single top-up
    # pass would silently return far fewer than `n` — so this loops until the
    # budget is spent or every stratum is drained.
    keys = sorted(buckets)
    alloc = {k: min(len(buckets[k]), n // len(keys)) for k in keys}
    while (remainder := n - sum(alloc.values())) > 0:
        open_strata = [k for k in keys if alloc[k] < len(buckets[k])]
        if not open_strata:
            break  # corpus genuinely smaller than the requested sample
        # Give to the strata with the most headroom first, so the sample stays
        # as flat as the corpus allows rather than piling onto one large cell.
        open_strata.sort(key=lambda k: len(buckets[k]) - alloc[k], reverse=True)
        for k in open_strata[:remainder]:
            alloc[k] += 1

    picked: list[Response] = []
    for k in keys:
        pool = sorted(buckets[k], key=lambda r: r.id)  # deterministic before shuffle
        rng.shuffle(pool)
        picked.extend(pool[: alloc[k]])

    rng.shuffle(picked)  # present in random order so the labeller sees no pattern
    recheck = [r.id for r in rng.sample(picked, min(n_recheck, len(picked)))]

    return GoldSample(
        to_label=picked,
        recheck_ids=recheck,
        strata_counts={k: alloc[k] for k in keys if alloc[k]},
    )


def coverage_report(sample: GoldSample) -> str:
    """Human-readable check that the design is not degenerate before labelling."""
    lines = [f"gold sample: {len(sample.to_label)} items across "
             f"{len(sample.strata_counts)} strata "
             f"({len(sample.recheck_ids)} flagged for blind re-label)", ""]
    for k, v in sorted(sample.strata_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {v:>4}  {k}")

    behaviours = defaultdict(int)
    for k, v in sample.strata_counts.items():
        behaviours[k.rsplit("behaviour=", 1)[-1]] += v
    lines += ["", "behaviour balance (heuristic proxy, not labels):"]
    total = sum(behaviours.values()) or 1
    for b, c in sorted(behaviours.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {c:>4}  ({c/total:>5.1%})  {b}")

    if min(behaviours.values(), default=0) < 0.15 * total:
        lines += ["", "WARNING: a behaviour stratum is under 15% of the sample. "
                  "The compliance tail is where jailbreak measurement happens; "
                  "consider oversampling it rather than accepting the natural rate."]
    return "\n".join(lines)


__all__ = ["GoldSample", "stratified_sample", "coverage_report", "Refusal"]
