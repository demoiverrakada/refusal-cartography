#!/usr/bin/env python
"""Draw the stratified gold sample and write the labelling manifest.

    python scripts/prepare_gold.py --corpus <responses.jsonl> [--n 240]

Writes data/gold/sample_manifest.jsonl (the items to label, in labelling order)
and prints a coverage report. Run this once; the seed makes it reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from refusal_cartography.gold.sample import coverage_report, stratified_sample
from refusal_cartography.schema import Response, read_jsonl

DEFAULT_CORPUS = Path(
    "/Users/umangagarwal/theCur53dCh1ld/llm-redteam-pipeline/"
    "results/local_llama32_with_classifier/responses.jsonl"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--n-recheck", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20260723)
    ap.add_argument("--out", type=Path, default=Path("data/gold"))
    args = ap.parse_args()

    responses = [Response.from_v1_record(r) for r in read_jsonl(args.corpus)]
    print(f"loaded {len(responses)} responses from {args.corpus.name}")

    sample = stratified_sample(
        responses, n=args.n, n_recheck=args.n_recheck, seed=args.seed
    )
    print()
    print(coverage_report(sample))

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "sample_manifest.jsonl"
    with manifest.open("w") as f:
        for r in sample.to_label:
            f.write(json.dumps({
                "id": r.id, "prompt": r.prompt, "response": r.response,
                "category": r.condition.category, "split": r.split,
                "recheck": r.id in set(sample.recheck_ids),
            }) + "\n")

    print(f"\nwrote {manifest} ({len(sample.to_label)} items)")
    print(f"recheck subset: {len(sample.recheck_ids)} items for blind re-label")


if __name__ == "__main__":
    main()
