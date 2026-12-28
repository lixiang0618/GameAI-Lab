"""Frozen state values, by observed eventual outcome."""
import json
from statistics import median
from replay108501_review import ROOT

groups = {}
captures = []
for path in (ROOT/"test108801").glob("*.json"):
    seed, seat, opponent, model = path.stem.split("-")
    row = json.loads(path.read_text())
    v = row["values"]
    assert len(v) == min(513, row["steps"] - row["start"])
    if row["result"] == "loss" and len(v) <= 512:
        original = json.loads((ROOT / "test108601" / f"{seed}-{seat}-{opponent}.json").read_text())[model]
        if original["reason"] == "cut":
            original = json.loads((ROOT / "test108701" / path.name).read_text())
        if original["reason"] == "hq_capture":
            captures.append(v[-1])
    groups.setdefault((opponent, model, row["result"]), []).append(v)
assert sum(map(len, groups.values())) == 111
for key, rows in sorted(groups.items()):
    print(key, len(rows), sum(v[0] > 0 for v in rows),
          round(median(v[0] for v in rows), 3),
          round(median(v[-1] for v in rows if len(v) == 513), 3)
          if key[-1] == "win" else round(median(v[-1] for v in rows if len(v) <= 512), 3))
short = [v for key, rows in groups.items() for v in rows if key[-1] == "loss" and len(v) <= 512]
print("short losses", len(short), sum(v[-1] > 0 for v in short), median(v[-1] for v in short))
print("short HQ losses", len(captures), sum(x > 0 for x in captures))
