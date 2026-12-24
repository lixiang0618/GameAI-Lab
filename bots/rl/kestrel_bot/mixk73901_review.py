"""Paired development review of late sampling variants."""
from collections import Counter
from itertools import product
import json
import sys
from pathlib import Path
from statistics import median

root = Path("outputs/kestrel/ccnu")
first = int(sys.argv[1]) if len(sys.argv)>1 else 73801
first, target = {73801:(73801,73901), 74201:(74201,74301),
                 74401:(73801,74401), 74501:(74201,74501),
                 75501:(73801,75501), 75601:(74201,75601)}[first]
pairs = []
for trial in (first,target):
    assert "TEST_COMPLETE" in (root/f"test{74301 if trial==74201 else trial}.log").read_text()
    assert len(list((root/f"test{trial}").glob("*.json"))) == 128
for seed,name,seat in product(range(first,first+16),("AdvancedBot","MasterBot","K","B"),(1,2)):
    a,b = [json.loads((root/f"test{t}/{seed}-{name}-{seat}.json").read_text()) for t in (first,target)]
    for g in (a,b):
        assert (g["seed"],g["opponent"],g["seat"]) == (seed,name,seat)
        assert 0 < g["decisions"] <= 16384 and g["result"] in ("win","loss","draw","open")
    assert b["switch"] == 2048
    if target in (73901,74301):
        assert b["power"] == .25
    else:
        assert b["top_p"] == (.8 if target in (75501,75601) else .9)
    for k in ("checkpoints","potential_samples"):
        assert [x for x in a[k] if x["step"]<=2048] == [x for x in b[k] if x["step"]<=2048]
    if a["decisions"]<=2048:
        assert all(a[k]==b[k] for k in ("decisions","result","position","taken"))
    pairs.append((a,b))
for limit in (4096,8192,16384):
    def result(g):
        return g["result"] if g["decisions"]<=limit else "open"
    print(limit, Counter((result(a),result(b)) for a,b in pairs))
    print(Counter((b["opponent"],result(b)) for a,b in pairs))
wins = [(a,b) for a,b in pairs if a["decisions"]>2048 and a["result"]==b["result"]=="win"]
print("paired wins",len(wins))
for key in ("decisions","completed_rounds","move","attack","end_turn"):
    def value(g):
        return g[key] if key in g else g["taken"].get(key,0)
    diff = [value(b)-value(a) for a,b in wins]
    print(key, sum(diff), median(diff),sum(x<0 for x in diff))

if target in (75501,75601):
    previous = {75501:74401,75601:74501}[target]
    comparison = []
    for a,b in pairs:
        name = "{seed}-{opponent}-{seat}.json".format(**a)
        c = json.loads((root/f"test{previous}"/name).read_text())
        assert c["top_p"]==.9 and c["switch"]==2048
        assert all(c[k]==a[k] for k in ("seed","opponent","seat"))
        for key in ("potential_samples","checkpoints"):
            assert [x for x in c[key] if x["step"]<=2048]==[x for x in a[key] if x["step"]<=2048]
        comparison.append((c,b))
    for cap in (4096,8192,16384):
        def at(g):
            return "open" if g["decisions"]>cap else g["result"]
        print("0.9 -> 0.8",cap,Counter((at(c),at(b)) for c,b in comparison))
    for group in zip(*comparison):
        lengths = sorted(g["decisions"] for g in group)
        print("p90 p95 max",lengths[115], lengths[121], lengths[-1])
    print("median delta",median(b["decisions"]-c["decisions"] for c,b in comparison
                                if c["decisions"]>2048 and c["result"]==b["result"]=="win"))
