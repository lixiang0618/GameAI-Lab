"""Compare turn-start resources and end-of-round military balance."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json

root = Path("outputs/kestrel/ccnu")
for model in (1, 2):
    rows = []
    for path in (root / "opening63801").glob(f"*-{model}.json"):
        data = json.loads(path.read_text())
        assert data["identical"] and [t["player"] for t in data["turns"]] == [1, 2]*10
        rows.append(data["turns"])
    assert len(rows) == 48
    for i in (0, 1):
        print(model, i+1, Counter((r[i]["gold"], len(r[i]["buys"])) for r in rows))
    for n in (1, 5, 10):
        print(n, *(mean(r[2*n-1][k][1]-r[2*n-1][k][0] for r in rows) for k in ("units", "hp")))
