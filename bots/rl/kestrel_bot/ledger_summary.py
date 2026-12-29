"""Signed HP change per game attributable to each action category."""
import json
from collections import Counter
from pathlib import Path
import sys


def report(path):
    lines = Path(path).read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("[1")]
    assert [(s, p) for s, p, _, _ in rows] == [(s, p) for s in range(113001, 113017) for p in (1, 2)]
    for result in ("win", "loss"):
        subset = [r for _, _, y, r in rows if y == result]
        for block in range(4):
            change = Counter()
            for ledger in subset:
                for key, value in ledger.items():
                    fields = key.split(":")
                    if len(fields) != 4 or int(fields[0]) != block:
                        continue
                    _, side, kind, hp = fields
                    change[kind] += value if hp == "hp0" else -value
            print(result, block, {k: round(v/len(subset), 1) for k, v in change.items() if v})


if __name__ == "__main__":
    report(sys.argv[1])
