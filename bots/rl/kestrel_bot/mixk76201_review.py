"""Read only complete pairs, grouped by seat and map."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import json

root = Path("outputs/kestrel/ccnu/test76201")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==48
pairs = []
for seed,board,seat in product(range(76201,76209),("valley","forward","open"),(1,2)):
    r = json.loads((root/f"{seed}-{board}-{seat}.json").read_text())
    assert r["board"]==board and 0<=r["mean_tv"]<=1
    assert r["path"]=="mixk70001/batch2048/step3569664.pt"
    assert r["reference"]=="control_v1/step3241984.pt"
    for g in (r["base"],r["trial"]):
        assert (g["seed"],g["seat"])==(seed,seat)
        assert max(g["moves"])<=16384 and (g["stop"]=="decisions")==(g["result"]=="open")
    pairs.append(r)
for limit in (4096,8192,16384):
    def outcome(g):
        return "open" if max(g["moves"])>limit else g["result"]
    for key in ("all","valley","forward","open",1,2):
        rows = [r for r in pairs if key in ("all",r["board"],r["base"]["seat"])]
        changes = Counter((outcome(r["base"]),outcome(r["trial"])) for r in rows)
        print(limit,key,changes,median(r["mean_tv"] for r in rows))
