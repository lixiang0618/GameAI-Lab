"""Validate selected native openings and report paired first-attack outcomes."""
from collections import Counter
from pathlib import Path
from statistics import median
import json

root = Path("outputs/kestrel/ccnu")
assert "TEST_COMPLETE" in (root/"test76601.log").read_text()
rows = []
for path in sorted((root/"test76501").glob("*.json")):
    g = json.loads(path.read_text())
    first = next(e for e in g["events"] if e["action"]=="attack")
    if first["side"]!=g["seat"]:
        continue
    seed,board,seat = path.stem.split("-")
    batch = int(seed)//100*100+1
    base = json.loads((root/f"test{batch}"/path.name).read_text())["base"]
    r = json.loads((root/"test76601"/path.name).read_text())
    c,t = r["change"],r["trial"]
    assert (t["seed"],t["seat"],c["turn"])==(int(seed),int(seat),first["rounds"])
    assert c["alternative"]!="attack" and 0<=c["mass"]<=1.000001
    assert g["result"]==base["result"] and max(t["moves"])<=16384
    rows.append((base,t,c,board,seat,batch))
assert len(rows)==len(list((root/"test76601").glob("*.json")))==67
print(Counter(c["alternative"] for _,_,c,*_ in rows))
for key in ("all","forward","valley","open","1","2",75801,76201,76401):
    group = [r for r in rows if key=="all" or key in r[3:]]
    print(key,median(r[2]["mass"] for r in group))
    for limit in ((4096,8192,16384) if key=="all" else (16384,)):
        def outcome(g):
            return g["result"] if max(g["moves"])<=limit else "open"
        print(limit,Counter((outcome(a),outcome(b)) for a,b,*_ in group))
