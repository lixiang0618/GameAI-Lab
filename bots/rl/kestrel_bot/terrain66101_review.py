"""Compare paired outcomes and shared-state KL, averaging within each game first."""
from collections import Counter
from itertools import product
from statistics import mean, median
from pathlib import Path
import json
import math


def review(first=66101, *, archive=None):
    root = Path(f"outputs/kestrel/ccnu/test{archive or first}")
    if first == 66401:
        assert archive in (66101, 66201)
        root = Path("outputs/kestrel/ccnu/test66401") / ("repeat" if archive == 66201 else "original")
    control, terrain = ("base65801", "terrain66201") if archive == 66201 else ("long65401", "terrain66101")
    boards = ("valley", "forward", "open")
    models = ("control", "terrain")
    assert len(list(root.glob("*.json"))) == 96*len(models)
    net = [0]*8
    for opp in ("segment", "old"):
        pairs = []
        for model in models:
            games = []
            for seed, board, seat in product(range(first, first+8), boards, (1, 2)):
                g = json.loads((root / f"{board}-{seed}-{opp}-{seat}-{model}.json").read_text())
                assert (g["board"], g["seed"], g["seat"], g["opponent"], g["model"]) == (board, seed, seat, opp, model)
                assert g["base"] == seed*100 + boards.index(board)*10
                assert g["paths"]["anchor"] == "extend64201/batch2048/step3364864.pt"
                assert g["paths"]["control"] == f"{control}/batch2048/step3569664.pt"
                assert g["paths"]["terrain"] == f"{terrain}/batch2048/step3569664.pt"
                assert g["paths"]["segment"] == "segment64001/batch2048/step3364864.pt"
                assert g["paths"]["old"] == "control_v1/step3241984.pt"
                assert sum(x[1] for x in g["kl"]) == len(g["hq_turns"])
                assert all(math.isfinite(x) and x >= -1e-5 for row in g["kl"] for x in row[2:])
                g["cap"] = max(g["moves"])
                games.append(g)
            pairs.append([g["result"] for g in games])
            hq = [g for g in games if g["reason"]=="hq_capture" and g["result"]=="loss"]
            print(opp, model, "HQ losses/HP lead", len(hq), sum(g["position"]["hp"][0]>g["position"]["hp"][1] for g in hq))
            def response(g):
                turns = g["hq_turns"].values()
                if any(t["attacks"] for t in turns):
                    return "attacked"
                return "ignored" if any(t["offered"] for t in turns) else "unavailable"
            print("HQ response", Counter(response(g) for g in hq))
            for cap in (4096,8192,16384):
                print(cap,Counter(g["result"] if g["cap"]<=cap else "open" for g in games))
            print(200, Counter(g["result"] if g["round"]<=200 else "open" for g in games))
            print("wins", Counter(g["seat"] for g in games if g["result"]=="win"), "median round", median(g["round"] for g in games))
            print("map seats", Counter((g["board"],g["seat"]) for g in games if g["result"]=="win"))
            print("maps", Counter(g["board"] for g in games if g["result"]=="win"))
            for attacked in (False,True):
                rows = [[x for x in g["kl"] if x[1]==attacked] for g in games]
                means = [tuple(mean(x[i] for x in row) for i in (2,3)) for row in rows if row]
                print("HQ" if attacked else "regular",len(means), [round(mean(v),5) for v in zip(*means)],sum(a>b for a,b in means))
        for i in (0,):
            for j, (a,b) in enumerate(zip(*pairs, strict=True)):
                net[j//6] += (b=="win") - (a=="win")
            print(models[i], "vs terrain", Counter(zip(pairs[i],pairs[1],strict=True)))
            print("net wins by seed", [sum((b=="win")-(a=="win") for a,b in zip(
                pairs[i][j:j+6], pairs[1][j:j+6], strict=True)) for j in range(0,48,6)])


    print("terrain minus control across opponents by seed", net)
    return net


if __name__ == "__main__":
    review()
