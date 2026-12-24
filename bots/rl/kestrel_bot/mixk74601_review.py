"""Audit paired duel stops at the first action beyond either player's budget."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

target = 75801 if "75801" in sys.argv else 75701 if "75701" in sys.argv else 74701 if "74701" in sys.argv else 74601
first = 74701 if target == 75701 else target
root = Path(f"outputs/kestrel/ccnu/test{target}")
partial = "--partial" in sys.argv
if not partial:
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
    assert len(list(root.glob("*.json"))) == 48
rows = []
for seed, board, seat in product(range(first,first+8), ("valley","forward","open"), (1,2)):
    path = root/f"{seed}-{board}-{seat}.json"
    if partial and not path.exists():
        continue
    r = json.loads(path.read_text())
    assert (r["seed"],r["board"],r["seat"]) == (seed,board,seat)
    assert r["path"] == "mixk70001/batch2048/step3569664.pt"
    assert r["reference"] == "control_v1/step3241984.pt"
    assert r["switch"] == 2048 and r["top_p"] == (.8 if target in (75701,75801) else .9)
    a,b = r["base"],r["nucleus"]
    for g in (a,b):
        assert (g["seed"],g["seat"]) == (seed,seat)
        assert max(g["moves"])<=16384
        assert (g["result"]=="open") == (g["stop"]=="decisions")
    def prefix(g):
        return [x for x in g["trace"] if x["moves"][seat-1]<=2048]
    assert prefix(a)==prefix(b)
    if a["moves"][seat-1]<=2048:
        assert a==b
    if first in (74701,75801):
        snap = r["snapshot"]
        assert (snap is not None) == (a["moves"][seat-1]>2048)
        assert r["active"] == (snap is not None and snap["units"][0]>=2*max(1,snap["units"][1]))
        if not r["active"]:
            assert a == b
    if target == 75701:
        old = json.loads((root.parent/"test74701"/path.name).read_text())
        assert old["base"]==a and old["snapshot"]==r["snapshot"]
        assert r["reused"] == (not r["active"])
        if r["reused"]:
            assert b==old["nucleus"]
        r["previous"] = old["nucleus"]
    rows.append(r)
assert rows
if first in (74701,75801):
    print("active",sum(r["active"] for r in rows))
for limit in (4096,8192,16384):
    def outcome(g):
        return "open" if max(g["moves"])>limit else g["result"]
    for board in ("all","valley","forward","open"):
        print(limit,board,Counter((outcome(r["base"]), outcome(r["nucleus"]))
                                  for r in rows if board in ("all",r["board"])))

    if target==75701:
        print("active 0.9 -> 0.8",Counter((outcome(r["previous"]),outcome(r["nucleus"]))
                                         for r in rows if r["active"]))

if first in (74701,75801):
    from statistics import median
    active = [r for r in rows if r["active"]]
    delta = [r["nucleus"]["moves"][r["seat"]-1]-r["base"]["moves"][r["seat"]-1]
             for r in active if r["nucleus"]["result"]==r["base"]["result"]=="win"]
    print("activated outcomes",Counter((r["base"]["result"],r["nucleus"]["result"]) for r in active))
    print("paired wins, faster, median delta",len(delta),sum(v<0 for v in delta),median(delta) if delta else None)
