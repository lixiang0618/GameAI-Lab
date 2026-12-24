"""Independent replication, including unchanged non-triggered games."""
from collections import Counter
from itertools import product
from pathlib import Path
import json

root = Path("outputs/kestrel/ccnu/test76701")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==96
rows = []
for seed,board,seat in product(range(76701,76717),("valley","forward","open"),(1,2)):
    r = json.loads((root/f"{seed}-{board}-{seat}.json").read_text())
    assert r["board"]==board and r["reference"]=="control_v1/step3241984.pt"
    assert r["path"]=="mixk70001/batch2048/step3569664.pt"
    trigger = bool(r["first"] and r["first"][0]==seat)
    assert trigger==(r["trial"] is not None)
    if trigger:
        assert r["change"]["turn"]==r["first"][1]
        assert r["change"]["alternative"]!="attack"
    a,b = r["base"],r["trial"] or r["base"]
    for g in (a,b):
        assert (g["seed"],g["seat"])==(seed,seat)
        assert max(g["moves"])<=16384 and (g["stop"]=="decisions")==(g["result"]=="open")
    label = "same" if trigger and r["after"]==r["first"] else "changed" if trigger else "untouched"
    rows.append((a,b,board,seat,label,"trigger" if trigger else None))
for key in ("all","trigger","same","changed","untouched","valley","forward","open",1,2):
    group = [r for r in rows if key=="all" or key in r[2:]]
    for limit in ((4096,8192,16384) if key=="all" else (16384,)):
        def result(g):
            return g["result"] if max(g["moves"])<=limit else "open"
        print(key,limit,len(group),Counter((result(a),result(b)) for a,b,*_ in group))
print("seed deltas", [sum((b["result"]=="win")-(a["result"]=="win") for a,b,*_ in rows if a["seed"]==s)
                      for s in range(76701,76717)])
