"""Early log completeness and natural Seize candidates on the D392 boards."""
from collections import defaultdict
import json
from statistics import median
from replay108501_review import ROOT

logs = list(map(json.loads, (ROOT.parent / "metrics.jsonl").read_text().splitlines()))
assert all(r["update"] == i and r["steps"] == 512*i for i, r in enumerate(logs, 1))
print(len(logs), "logged seize", sum("seize" in str(r).lower() for r in logs))
groups = defaultdict(list)
paths = list((ROOT / "test109901").glob("*.json"))
assert len(paths) == 28
for path in paths:
    rows = json.loads(path.read_text())
    original = json.loads((ROOT / "test109801" / path.name).read_text())
    assert len(rows) == len(original) == 16
    for (k, candidates), (prior, audit) in zip(rows, original):
        assert k == prior
        wins = [c for c in candidates or [] if c["kind"] == "h" and c["finish"]]
        assert [c["p"] for c in wins] == ([audit["probs"]] if audit else [])
        for c in candidates or []:
            groups[c["kind"], c["finish"]].append(c)
for label, rows in sorted(groups.items()):
    print(label, len(rows), {k: "%.3g" % median(r["p"][k]*r["choices"] for r in rows)
                             for k in rows[0]["p"]})
