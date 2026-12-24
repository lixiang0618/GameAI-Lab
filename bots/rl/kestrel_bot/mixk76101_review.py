"""Pair the TV decomposition with native trajectories and check monotonicity."""
from pathlib import Path
from statistics import mean
import json

root = Path("outputs/kestrel/ccnu")
files = sorted((root/"test76101").glob("*.json"))
assert len(files)==48 and "TEST_COMPLETE" in (root/"test76101.log").read_text()
groups = {}
checks = steps = edges = 0
for path in files:
    data = json.loads(path.read_text())
    old = json.loads((root/"test76001"/path.name).read_text())["rows"]
    checks += len(data["audits"])
    edges += sum(data["audits"])
    increments = []
    for (k,a,t,e),(full,kind,_) in zip(data["rows"],old,strict=True):
        assert abs(e-full)<1e-5 and abs(k-kind)<1e-5
        parts = (k,a-k,t-a,e-t)
        assert min(parts)>=-1e-5
        increments.append(parts)
    steps += len(increments)
    for key in ("all",*path.stem.split("-")[1:]):
        groups.setdefault(key,[]).append(list(map(mean,zip(*increments))))
print(checks,edges,steps)
for key,rows in groups.items():
    parts = list(map(mean,zip(*rows)))
    print(key,len(rows),*[round(x,4) for x in parts],round(sum(parts),4))
