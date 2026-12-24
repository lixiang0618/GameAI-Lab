"""Check early versus late and unmodified sampling on aligned games."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import json
import sys

target = int(sys.argv[1]) if len(sys.argv)>1 else 74801
first, late = {74801:(73801,74401),74901:(74201,74501)}[target]
root = Path("outputs/kestrel/ccnu")
assert "TEST_COMPLETE" in (root/f"test{target}.log").read_text()
assert len(list((root/f"test{target}").glob("*.json"))) == 128
rows = []
for seed,name,seat in product(range(first,first+16),("AdvancedBot","MasterBot","K","B"),(1,2)):
    games = [json.loads((root/f"test{t}/{seed}-{name}-{seat}.json").read_text()) for t in (first,late,target)]
    a,b,c = games
    for g in games:
        assert (g["seed"],g["opponent"],g["seat"]) == (seed,name,seat)
        assert 0 < g["decisions"] <= 16384 and g["result"] in ("win","loss","open","draw")
        for key in ("potential_samples","checkpoints"):
            prefix = lambda r: [x for x in r[key] if x["step"]<=1024]
            assert prefix(g)==prefix(a)
    assert c["switch"]==1024 and b["switch"]==2048 and c["top_p"]==b["top_p"]==.9
    p = a["potential_samples"][8] if a["decisions"]>1024 else None
    assert c["snapshot"] == ({k:p[k] for k in ("rounds","units","hp")} if p else None)
    assert c["active"] == (p is not None and p["units"][0]>=2*max(1,p["units"][1]))
    if not c["active"]:
        assert all(c[k]==a[k] for k in ("decisions","result","position","taken"))
    rows.append(games)
print("active",sum(c["active"] for a,b,c in rows))
for limit in (4096,8192,16384):
    def outcome(g):
        return g["result"] if g["decisions"]<=limit else "open"
    print(limit,Counter((c["opponent"],outcome(c)) for a,b,c in rows))
    for i in (0,1):
        print(i,Counter((outcome(r[i]),outcome(r[2])) for r in rows))
for i in (0,1):
    for k in ("decisions","completed_rounds"):
        d=[r[2][k]-r[i][k] for r in rows if r[2]["active"] and r[2]["result"]==r[i]["result"]=="win"]
        print(i,k,len(d),median(d),sum(x<0 for x in d))
