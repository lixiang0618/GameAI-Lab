"""Audit terminal feedback by actual completed opponent, never rollout tail."""
from collections import Counter
import json
from pathlib import Path


def review(root, start):
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == list(range(start+1, start+81))
    games = [g for r in rows for g in r["completed"]]
    assert len(games) == sum(r["reward_nonzero"] for r in rows)
    assert sum(dict(win=2, loss=-2, open=-1)[g["result"]] for g in games) == sum(
        r["reward_sum"] for r in rows)
    print(root, Counter((g["version"].split("/")[-1], g["result"]) for g in games))


if __name__ == "__main__":
    base = Path("outputs/kestrel/ccnu")
    review(base / "anchor6332/anchor_v1/control_v1", 6332)
    review(base / "defense6412/control_v1", 6412)
