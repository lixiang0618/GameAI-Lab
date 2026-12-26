"""Predeclared forward landmarks. Stored turn indices start at zero."""
from statistics import median
from trace81001_review import ROOT, json, review, Counter, defaultdict


def landmark(first):
    root = ROOT/f"test{first}"
    groups = defaultdict(Counter)
    leads = defaultdict(list)
    for path in root.glob("*.json"):
        for g in json.loads(path.read_text())["games"].values():
            seat = g["seat"]
            if "10" not in g["forces"]:
                groups[seat,"excluded"]["early"] += 1
                continue
            label = g["result"]
            group = groups[seat,label]
            group["n"] += 1
            hp = [g["forces"][str(t)]["hp"] for t in range(5,10)]
            behind = [a<b for a,b in hp]
            if any(a and b for a,b in zip(behind,behind[1:])):
                group["hp"] += 1
            if any(5<=int(t)<10 for t in g["hq"]):
                group["hq"] += 1
            for t in range(5,10):
                if str(t) in g["hq"] or (t>5 and behind[t-5] and behind[t-6]):
                    group["either"] += 1
                    leads[seat,label].append(g["round"]-t-1)
                    break
    for key,c in sorted(groups.items()):
        print(first,key,dict(c),median(leads[key]) if leads[key] else None)


if __name__ == "__main__":
    review(81101)
    for first in (81001,81101):
        landmark(first)

def timing(first):
    groups = defaultdict(list)
    for path in (ROOT/f"test{first}").glob("*.json"):
        for g in json.loads(path.read_text())["games"].values():
            if g["result"] != "loss":
                continue
            behind = {int(t) for t,v in g["forces"].items()
                      if int(t)>=5 and v["hp"][0]<v["hp"][1]}
            hits = {t for t in behind if t-1 in behind} | set(map(int,g["hq"]))
            groups[g["reason"]].append(g["round"]-1-min(hits) if hits else None)
    for label,values in groups.items():
        obs = [v for v in values if v is not None]
        print(first,label,len(values),len(obs),median(obs),sum(x>=5 for x in obs))


if __name__ == "__main__":
    for first in (81001,81101):
        timing(first)
