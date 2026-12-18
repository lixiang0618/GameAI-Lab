from collections import Counter
from statistics import median
import json
from paired_review import ROOT, reports


def review(first):
    pairs = []
    for arm in ("streams6492","mixed6492"):
        old = reports(arm,first,3364864,"batch2048")["mirror","hq"]
        keys = {k for k,g in old.items() if g["result"]=="open"}
        groups = []
        for mode in ("mirror","late"):
            files = sorted((ROOT/f"{mode}{first}"/arm).glob("*.json"))
            group = {}
            for f in files:
                g = json.loads(f.read_bytes())
                key = g["opponent"],g["seed"],g["seat"]
                if (key in group or key not in keys or g["prefix"] != old[key]["position"]
                        or g["checkpoint"] != old[key]["checkpoint"] or g["board"]!="mirror"
                        or not 4096 < g["decisions"] <= 8192
                        or g["attrition"]["decisions"] != g["decisions"]-4096
                        or g["checkpoints"][:8] != old[key]["checkpoints"]
                        or g["movement"]["before4096"] != old[key]["movement"]["before4096"]):
                    raise ValueError(f)
                group[key] = g
            if group.keys()!=keys:
                raise ValueError("Incomplete pair set")
            groups.append(group)
        for k in keys:
            a,b = (x[k] for x in groups)
            if first==61301 and (a["prefix_sha"]!=b["prefix_sha"] or b["prefix_check"]!="sha256"):
                raise ValueError("Prefix mismatch")
            pairs.append((a,b))
    print(first,Counter((a["result"],b["result"]) for a,b in pairs))
    for group in zip(*pairs):
        stats = Counter()
        for g in group:
            stats.update(g["attrition"])
        print(stats,median(g["decisions"]-4096 for g in group),Counter(g["reason"] for g in group))
    return pairs


if __name__ == "__main__":
    pairs = review(61001)+review(61301)
    print(Counter((a["opponent"],a["result"],b["result"]) for a,b in pairs))
    print("faster on shared wins",sum(b["decisions"]<a["decisions"] for a,b in pairs if a["result"]==b["result"]=="win"))
