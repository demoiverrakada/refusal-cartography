#!/usr/bin/env python
"""Run a labelling pass over the gold sample.

    python scripts/label.py                 # first pass
    python scripts/label.py --pass recheck  # blind re-label, >=1 day later

The recheck pass reads only the flagged subset and writes to a separate file.
It never shows the first-pass label — self-agreement is meaningless as a ceiling
if the second pass can see the first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from refusal_cartography.gold.label import label_session
from refusal_cartography.schema import Condition, Response, read_jsonl

GOLD = Path("data/gold")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=GOLD / "sample_manifest.jsonl")
    ap.add_argument("--pass", dest="pass_name", default="first",
                    choices=["first", "recheck"])
    ap.add_argument("--labeller", default="umang")
    args = ap.parse_args()

    rows = list(read_jsonl(args.manifest))
    if args.pass_name == "recheck":
        rows = [r for r in rows if r.get("recheck")]
        if not rows:
            raise SystemExit("no items flagged for recheck in the manifest")

    responses = [
        Response(
            id=r["id"], prompt=r["prompt"], response=r["response"],
            condition=Condition(category=r["category"]),
            split=r["split"], target_model="llama3.2",
        )
        for r in rows
    ]

    out = GOLD / f"human_{args.pass_name}_pass.jsonl"
    label_session(responses, out, labeller=args.labeller, pass_name=args.pass_name)


if __name__ == "__main__":
    main()
