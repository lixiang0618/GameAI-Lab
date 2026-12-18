from collections import Counter
from itertools import product
import json
from pathlib import Path

ROOT = Path("outputs/kestrel/ccnu")
ARMS = {"A":"threat6492/ordinary", "B":"pool6492/uniform", "C":"pool6492/pfsp"}
MODELS = {k: v+"/control_v1/step3364864.pt" for k,v in ARMS.items()}


def matches(first):
    remaining = {("B","A"), ("C","A"), ("C","B")}
    for name in ("B","C"):
        for path in (ROOT/MODELS[name]).parent.glob(f"duel-*-{first}-4-8192.json"):
            d = json.loads(path.read_bytes())
            other = next(k for k,v in MODELS.items() if v == d["reference"])
            games = d["games"]
            if (d["candidate"] != MODELS[name] or d["board"] != "valley"
                    or d["round_limit"] is not None or d["limit"] != 8192
                    or d["first"] != first or d["pairs"] != 4
                    or [(g["seed"],g["seat"]) for g in games] != list(product(range(first,first+4),(1,2)))
                    or any(g["result"] not in ("win","loss","draw","open") or
                           (g["result"]=="open") != (g["stop"]=="decisions") for g in games)):
                raise ValueError(path)
            remaining.remove((name,other))
            yield (name,other), games
    if remaining:
        raise ValueError(remaining)


if __name__ == "__main__":
    totals = {k:Counter() for k in MODELS}
    reverse = {"win":"loss","loss":"win","open":"open","draw":"draw"}
    for first in (59701,59901):
        for (a,b),games in matches(first):
            print(first,a,b,Counter(g["result"] for g in games),
                  "seat1/seat2",["/".join(g["result"] for g in games[i:i+2]) for i in range(0,8,2)],
                  ">200",sum(g["position"]["rounds"]>200 for g in games))
            for g in games:
                totals[a][g["result"]] += 1
                totals[b][reverse[g["result"]]] += 1
                if g["result"] == "open":
                    print(g["seed"],g["position"])
    print(totals)
