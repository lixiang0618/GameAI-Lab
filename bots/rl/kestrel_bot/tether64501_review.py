"""Compare paired outcomes and shared-state KL, averaging within each game first."""
from collections import Counter
from itertools import product
from statistics import mean, median
from pathlib import Path
import json
import math


def review(first=64501):
    root = Path(f"outputs/kestrel/ccnu/test{first}")
    boards = ("valley", "forward", "open")
    models = ("control", "tether", "anchor") if first==64601 else ("control", "tether")
    assert len(list(root.glob("*.json"))) == 96*len(models)
    for opp in ("B", "old"):
        pairs = []
        for model in models:
            games = []
            for seed, board, seat in product(range(first, first+8), boards, (1, 2)):
                g = json.loads((root / f"{board}-{seed}-{opp}-{seat}-{model}.json").read_text())
                assert (g["board"], g["seed"], g["seat"], g["opponent"], g["model"]) == (board, seed, seat, opp, model)
                assert g["base"] == seed*100 + boards.index(board)*10
                assert g["paths"]["anchor"] == "extend64201/batch2048/step3364864.pt"
                assert g["paths"]["control"] == "extend64201/batch2048/step3487744.pt"
                assert g["paths"]["tether"] == "tether64501/batch2048/step3487744.pt"
                assert g["paths"]["old"] == "control_v1/step3241984.pt"
                assert sum(x[1] for x in g["kl"]) == len(g["hq_turns"])
                assert all(math.isfinite(x) and x >= -1e-5 for row in g["kl"] for x in row[2:])
                g["cap"] = g["decisions"] if opp=="B" else max(g["moves"])
                games.append(g)
            pairs.append([g["result"] for g in games])
            hq = [g for g in games if g["reason"]=="hq_capture" and g["result"]=="loss"]
            print(opp, model, "HQ losses/HP lead", len(hq), sum(g["position"]["hp"][0]>g["position"]["hp"][1] for g in hq))
            for cap in (4096,8192,16384):
                print(cap,Counter(g["result"] if g["cap"]<=cap else "open" for g in games))
            print(200, Counter(g["result"] if g["round"]<=200 else "open" for g in games))
            print("wins", Counter(g["seat"] for g in games if g["result"]=="win"), "median round", median(g["round"] for g in games))
            print("maps", Counter(g["board"] for g in games if g["result"]=="win"))
            for attacked in (False,True):
                rows = [[x for x in g["kl"] if x[1]==attacked] for g in games]
                means = [tuple(mean(x[i] for x in row) for i in (2,3)) for row in rows if row]
                print("HQ" if attacked else "regular",len(means), [round(mean(v),5) for v in zip(*means)],sum(a>b for a,b in means))
        for i in (0, 2) if len(models)==3 else (0,):
            print(models[i], "vs tether", Counter(zip(pairs[i],pairs[1],strict=True)))
            print("net wins by seed", [sum((b=="win")-(a=="win") for a,b in zip(
                pairs[i][j:j+6], pairs[1][j:j+6], strict=True)) for j in range(0,48,6)])


if __name__ == "__main__":
    review()

def pooled():
    """Use only matched arms available in both development runs."""
    for opp in ("B", "old"):
        outcomes = Counter()
        for first in (64501, 64601):
            folder = Path(f"outputs/kestrel/ccnu/test{first}")
            paths = sorted(folder.glob(f"*-{opp}-*-control.json"))
            assert len(paths) == 48
            for p in paths:
                a, b = [json.loads(p.with_name(p.name.replace("control", m)).read_text())
                        for m in ("control", "tether")]
                assert all(a[k] == b[k] for k in ("seed", "board", "seat", "base", "opponent"))
                outcomes[a["result"], b["result"]] += 1
        print(opp, outcomes)
