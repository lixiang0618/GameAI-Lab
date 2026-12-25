"""Paired HQ loss differences, resampling complete seeds."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import json


def review(root):
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
    assert len(list(root.glob("*.json"))) == 192
    parent = "defense6412/control_v1/step3323904.pt"
    pairs = [(f"credit{t}/span512/step3569664.pt", f"cap79101/{t}/step3569664.pt")
             for t in (78301,78601)]
    paths = {parent, *(k for pair in pairs for k in pair)}
    wins, losses, counts = Counter(), Counter(), {}
    for i,b,s in product(range(79401,79433),("valley","forward","open"),(1,2)):
        r = json.loads((root/f"{i}-{b}-{s}.json").read_text())
        assert (r["board"],r["opponent"],set(r["games"])) == (b,"B",paths)
        for k,g in r["games"].items():
            assert (g["seed"],g["seat"],g["opponent"]) == (i,s,"B")
            wins[k,g["result"]] += 1
            hq = int(g["result"]=="loss" and g["reason"]=="hq_capture")
            losses[k] += hq
            counts[i,b,s,k] = hq
    print(wins,losses)
    for old,new in pairs:
        for baseline in (old,parent):
            for board in (None,"valley","forward","open"):
                diff = Counter()
                for (i,b,s,k),value in counts.items():
                    if k==new and board in (None,b):
                        diff[i] += value-counts[i,b,s,baseline]
                rng = Random(79401)
                boot = sorted(sum(rng.choices(list(diff.values()), k=32)) for _ in range(5000))
                print(new, "minus", baseline, board, sum(diff.values()), boot[125], boot[4875])


if __name__=="__main__":
    review(Path("outputs/kestrel/ccnu/test79401"))
