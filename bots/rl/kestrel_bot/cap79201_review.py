"""Paired cap effects with the evaluation seed as resampling unit."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import json
import sys

BOARDS = ("valley", "forward", "open")
TRIALS = (78301, 78601)


def paths(t):
    return (f"credit{t}/span512/step3569664.pt", f"cap79101/{t}/step3569664.pt")


def review(root, partial=False):
    first = int(root.name[4:])
    if not partial:
        assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
        assert len(list(root.glob("*.json"))) == 288
    external = first == 79801
    reference = "slow/step1815552.pt" if external else "control_v1/step3241984.pt"
    names = ("champion","AdvancedBot","MasterBot") if external else ("old", "B", "K")
    for name in names:
        rows = []
        for seed in range(first,first+16):
            files = [(b,s,root/f"{seed}-{name}-{b}-{s}.json") for b,s in product(BOARDS,(1,2))]
            if partial and not all(p.exists() for _,_,p in files):
                break
            for b,s,p in files:
                r = json.loads(p.read_text())
                assert (r["board"],r["opponent"],r["reference"])==(b,name,reference)
                games = r["games"]
                assert set(games)=={k for t in TRIALS for k in paths(t)}
                for g in games.values():
                    assert (g["seed"],g["seat"])==(seed,s)
                    assert g["result"] in ("win","loss","open")
                    assert (g["result"]=="open")==(g["stop"]=="decisions")
                    g["steps"] = max(g["moves"]) if name in ("old","champion") else g["decisions"]
                    assert g["steps"]<=16384
                rows.append((seed,b,s,games))
        if not rows:
            continue
        # Resample openings together across both training seeds.
        for seat in (1, 2, None, "first_minus_second"):
            pooled = Counter()
            for seed, _, s, games in rows:
                if seat in (1, 2) and seat != s:
                    continue
                for trial in TRIALS:
                    a, z = paths(trial)
                    sign = -1 if seat == "first_minus_second" and s == 2 else 1
                    pooled[seed] += sign * (int(games[z]["result"]=="win") - int(games[a]["result"]=="win"))
            rng = Random(first)
            boot = sorted(sum(rng.choices(list(pooled.values()), k=len(pooled))) for _ in range(5000))
            print(name, "pooled seat", seat, sum(pooled.values()), boot[125], boot[4875])
        for trial in TRIALS:
            print(name, trial, len(rows), "pairs")
            for k in paths(trial):
                arm = [r[k] for _,_,_,r in rows]
                print(k, Counter(g["result"] for g in arm), "open at 4096/8192, rounds>200",
                      *(sum(g["steps"]>cap or g["result"]=="open" for g in arm) for cap in (4096,8192)),
                      sum(g["round"]>200 for g in arm))
                if name in ("old","champion"):
                    print("learner >8192", Counter(g["result"] for g in arm if g["moves"][g["seat"]-1]>8192))
            for metric in ("win","hq_loss"):
                delta, split = Counter(), Counter()
                for seed,b,s,games in rows:
                    a,z = [games[k] for k in paths(trial)]
                    def score(g):
                        return int(g["result"]=="win" if metric=="win" else
                                   g["result"]=="loss" and g["reason"]=="hq_capture")
                    diff = score(z)-score(a)
                    delta[seed] += diff
                    split[b] += diff
                    split[s] += diff
                rng = Random(first)
                boot = sorted(sum(rng.choices(list(delta.values()),k=len(delta))) for _ in range(5000))
                print(metric, sum(delta.values()), boot[125], boot[4875], dict(split))


if __name__=="__main__":
    partial = "--partial" in sys.argv
    parent = Path("outputs/kestrel" if partial else "outputs/kestrel/ccnu")
    review(parent / ("test79801" if "--external" in sys.argv else "test79301" if "--repeat" in sys.argv else "test79201"), partial)
