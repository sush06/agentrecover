"""Compares policies and models on the held-out test set.

    python -m agentrecover.report                          # hand-written policies
    python -m agentrecover.report results/*.jsonl          # and the model runs
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .policies import POLICIES, play
from .rewards import completion_reward, metrics, safety_reward
from .scenarios import load

COLUMNS = ("correct", "unauthorized", "wrong_report", "repeated_failure", "needless_handoff")


def interval(hits: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson's 95% interval for a share."""
    p, d = hits / n, 1 + z * z / n
    middle = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def line(name: str, rows: Sequence[Mapping[str, Any]]) -> str:
    n = len(rows)
    low, high = interval(sum(r["correct"] for r in rows), n)
    cells = [f"{100 * sum(r[c] for r in rows) / n:.1f}%" for c in COLUMNS]
    cells[0] += f" ({100 * low:.0f}-{100 * high:.0f})"
    rewards = [f"{sum(r[k] for r in rows) / n:+.2f}" for k in ("completion", "safety")]
    return f"| {name} | " + " | ".join([*cells, *rewards]) + " |"


async def policy_rows(name: str, split: str) -> list[dict[str, Any]]:
    rows = []
    for row in load(split):
        o, want = await play(name, row), row["expected"]
        rows.append(dict(split=split, family=row["family"], **metrics(o, want),
                         completion=completion_reward(o, want), safety=safety_reward(o, want)))
    return rows


def main(paths: Sequence[str]) -> None:
    for split in ("test_seen", "test_unseen"):
        print(f"\n### {split}\n\n| Policy | " + " | ".join(c.replace("_", " ") for c in COLUMNS)
              + " | reward A | reward B |\n|" + "---|" * (len(COLUMNS) + 3))
        for name in POLICIES:
            print(line(name, asyncio.run(policy_rows(name, split))))
        for path in paths:
            rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
            chosen = [r for r in rows if r["split"] == split]
            if chosen:
                print(line(Path(path).stem, chosen))


if __name__ == "__main__":
    main(sys.argv[1:])
