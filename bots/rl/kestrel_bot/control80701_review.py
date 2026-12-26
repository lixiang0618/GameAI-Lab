"""Pair archived K trajectories by opening and seat."""
import json
from pathlib import Path
from statistics import median
from itertools import product

ROOT = Path("outputs/kestrel/ccnu")


def review(first, trial):
    rows = []
    for seed, seat in product(range(first, first+32), (1, 2)):
        name = f"{seed}-valley-{seat}.json"
        ref = json.loads((ROOT/f"test{first}"/name).read_text())["games"]
        control = json.loads((ROOT/"test80701"/name).read_text())
        assert control["trial"] == trial
        row = (ref["defense6412/control_v1/step3323904.pt"], control["game"],
               ref[f"cap79101/{trial}/step3569664.pt"])
        assert all((g["seed"], g["seat"], g["opponent"]) == (seed, seat, "K") for g in row)
        rows.append(row)
    for label, games in zip(("parent", "8192", "12288"), zip(*rows)):
        wins = [g for g in games if g["result"] == "win"]
        print(trial, label, "wins", sum(g["decisions"] <= 4096 for g in wins), len(wins),
              "open", *(sum(g["decisions"] > k for g in games) for k in (4096,8192)),
              "round>200", sum(g["round"] > 200 for g in games),
              "median round/steps", median(g["round"] for g in games),
              median(g["decisions"] for g in games))
    for i,j in ((0,1),(1,2),(0,2)):
        print(i,j,"new/cleared",sum(r[i]["decisions"] <= 4096 < r[j]["decisions"] for r in rows),
              sum(r[j]["decisions"] <= 4096 < r[i]["decisions"] for r in rows))


        pairs = [(r[i],r[j]) for r in rows if r[i]["result"] == r[j]["result"] == "win"]
        # Symmetric decomposition of steps = rounds * decisions per round.
        duration = density = 0
        for a,b in pairs:
            x,y = a["round"],b["round"]
            u,v = a["decisions"]/x,b["decisions"]/y
            duration += (y-x)*(u+v)/2
            density += (v-u)*(x+y)/2
        delta = sum(b["decisions"]-a["decisions"] for a,b in pairs)
        assert abs(duration+density-delta) < 1e-6
        print("common wins",len(pairs),"delta/rounds/density",
              *(round(s/len(pairs),1) for s in (delta,duration,density)))


if __name__ == "__main__":
    assert "TEST_COMPLETE" in (ROOT/"test80701.log").read_text().splitlines()
    assert len(list((ROOT/"test80701").glob("*.json"))) == 128
    review(80501, 78301)
    review(80601, 78601)
