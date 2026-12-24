"""Frozen, same-seed comparison against archived raw controls."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import json
import sys

root = Path("outputs/kestrel/ccnu")
target = root/"test75901"
partial = "--partial" in sys.argv
if not partial:
    assert "TEST_COMPLETE" in target.with_suffix(".log").read_text()
    assert len(list(target.glob("*.json")))==48
pairs = []
for seed,board,seat in product(range(75801,75809),("valley","forward","open"),(1,2)):
    name = f"{seed}-{board}-{seat}.json"
    if partial and not (target/name).exists():
        continue
    a = json.loads((root/"test75801"/name).read_text())
    b = json.loads((target/name).read_text())
    for g in (a,b):
        assert (g["seed"],g["board"],g["seat"])==(seed,board,seat)
        assert g["path"]=="mixk70001/batch2048/step3569664.pt"
        assert g["reference"]=="control_v1/step3241984.pt"
    assert 0<=b["mean_tv"]<=1
    assert max(b["moves"])<=16384 and (b["stop"]=="decisions")==(b["result"]=="open")
    pairs.append((a["base"],b))
assert pairs
for limit in (4096,8192,16384):
    def result(g):
        return "open" if max(g["moves"])>limit else g["result"]
    for field in ("all","valley","forward","open",1,2):
        group = [(a,b) for a,b in pairs if field in ("all",b["board"],b["seat"])]
        if group:
            print(limit,field,Counter((result(a),result(b)) for a,b in group),
                  median(b["mean_tv"] for a,b in group))
