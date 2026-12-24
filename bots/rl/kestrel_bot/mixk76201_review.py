"""Read only complete pairs, grouped by seat and map."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import json

import sys
name = sys.argv[1] if len(sys.argv)>1 else "test76201"
assert name in ("test76201","test76301","test76401")
root = Path("outputs/kestrel/ccnu")/name
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==48
first = 76401 if name=='test76401' else 76201
pairs = []
for seed,board,seat in product(range(first,first+8),("valley","forward","open"),(1,2)):
    r = json.loads((root/f"{seed}-{board}-{seat}.json").read_text())
    assert r["board"]==board and 0<=r["mean_tv"]<=1
    assert r["path"]=="mixk70001/batch2048/step3569664.pt"
    assert r["reference"]=="control_v1/step3241984.pt"
    for g in (r["base"],r["trial"]):
        assert (g["seed"],g["seat"])==(seed,seat)
        assert max(g["moves"])<=16384 and (g["stop"]=="decisions")==(g["result"]=="open")
    if name=="test76301":
        control = json.loads((root.parent/"test76201"/f"{seed}-{board}-{seat}.json").read_text())
        assert r["base"]==control["base"]
    pairs.append(r)
for limit in (4096,8192,16384):
    def outcome(g):
        return "open" if max(g["moves"])>limit else g["result"]
    for key in ("all","valley","forward","open",1,2):
        rows = [r for r in pairs if key in ("all",r["board"],r["base"]["seat"])]
        changes = Counter((outcome(r["base"]),outcome(r["trial"])) for r in rows)
        print(limit,key,changes,median(r["mean_tv"] for r in rows))

for arm in ("base","trial"):
    games = [r[arm] for r in pairs]
    print(arm,median(g["round"] for g in games),Counter(g["reason"] for g in games))
    for t in (512,2048,4096):
        frames = [(g,g["trace"][t//512]) for g in games if len(g["trace"])>t//512]
        ahead = [g for g,f in frames if all(f[k][0]>f[k][1] for k in ("hp","units"))]
        print(arm,t,len(frames),len(ahead),Counter(g["result"] for g in ahead))
