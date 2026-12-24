from pathlib import Path
from statistics import mean, median
import json

root = Path("outputs/kestrel/ccnu")
files = sorted((root/"test76001").glob("*.json"))
assert len(files)==48 and "TEST_COMPLETE" in (root/"test76001.log").read_text()
summary = []
for path in files:
    g = json.loads(path.read_text())
    base = json.loads((root/"test75801"/path.name).read_text())["base"]
    assert g["trace"]==base["trace"][:2]
    summary.append(tuple(map(mean, zip(*g["rows"]))))
print("steps",sum(len(json.loads(p.read_text())["rows"]) for p in files))
print("median edge TV, kind TV, top disagreement",list(map(median,zip(*summary))))
