"""Audit paired duel stops at the first action beyond either player's budget."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

root = Path("outputs/kestrel/ccnu/test74601")
partial = "--partial" in sys.argv
if not partial:
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
    assert len(list(root.glob("*.json"))) == 48
rows = []
for seed, board, seat in product(range(74601,74609), ("valley","forward","open"), (1,2)):
    path = root/f"{seed}-{board}-{seat}.json"
    if partial and not path.exists():
        continue
    r = json.loads(path.read_text())
    assert (r["seed"],r["board"],r["seat"]) == (seed,board,seat)
    assert r["path"] == "mixk70001/batch2048/step3569664.pt"
    assert r["reference"] == "control_v1/step3241984.pt"
    assert r["switch"] == 2048 and r["top_p"] == .9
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
    rows.append(r)
assert rows
for limit in (4096,8192,16384):
    def outcome(g):
        return "open" if max(g["moves"])>limit else g["result"]
    for board in ("all","valley","forward","open"):
        print(limit,board,Counter((outcome(r["base"]), outcome(r["nucleus"]))
                                  for r in rows if board in ("all",r["board"])))
