"""Simultaneous one-sided bounds for nine fixed K states, not overall performance."""
import json
from math import isclose, log, sqrt
from statistics import median
from replay108501_review import ROOT


def review():
    files = sorted((ROOT / "test109001").glob("*.json"))
    assert len(files) == 9
    rows = []
    for path in files:
        row = json.loads(path.read_text())
        last = json.loads((ROOT / "test108902" / path.name).read_text())
        assert last["actions"] == 1 and row["actions"] > 1
        n = row["draws"]
        assert n == 128 and 0 <= row["losses"] <= n
        lower = max(0, row["losses"]/n - sqrt(log(len(files)/.05)/(2*n)))
        assert isclose(row["upper"], 2 - 4*lower)
        rows.append(row)
        print(path.stem, row["actions"], row["losses"], round(row["value"], 3),
              round(row["upper"], 3), row["value"] > row["upper"])
    print("losses", sum(r["losses"] for r in rows),
          "median", median(r["losses"] for r in rows),
          "above", sum(r["value"] > r["upper"] for r in rows),
          "end max", max(r["end_prob"] for r in rows))


if __name__ == "__main__":
    review()
