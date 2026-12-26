"""First observed enemy within Manhattan radius four of friendly HQ."""
from collections import Counter, defaultdict
from control80701_review import ROOT, json, product


def review(first):
    groups = defaultdict(Counter)
    for seed, seat in product(range(first,first+32), (1,2)):
        row = json.loads((ROOT/f"test{first}/{seed}-forward-{seat}.json").read_text())
        assert row["board"] == "forward" and len(row["games"]) == 5
        for g in row["games"].values():
            assert (g["seed"],g["seat"],g["opponent"]) == (seed,seat,"K")
            label = "win" if g["result"] == "win" else g["reason"]
            c = groups[label]
            c["total"] += 1
            local = g["local"]
            assert set(local) == set(g["forces"])
            t = next((k for k in sorted(local,key=int) if local[k]["nearest"]<=4),None)
            if t is None:
                c["absent"] += 1
                continue
            v = local[t]
            own,enemy = g["forces"][t]["hp"]
            assert v["enemy"] > 0
            c["ahead"] += own > enemy
            c["outmatched"] += v["friendly"] < v["enemy"]
            c["empty"] += v["friendly"] == 0
            c["ahead_empty"] += own > enemy and v["friendly"] == 0
            if own > enemy and v["friendly"] == 0:
                nxt = local.get(str(int(t)+1))
                if nxt is None:
                    c["ended"] += 1
                else:
                    c["reinforced"] += nxt["friendly"] > 0
                    c["clear"] += nxt["nearest"] > 4
                    c["closer"] += nxt["nearest"] < v["nearest"]
            c["on_hq"] += v["nearest"] == 0
            c["later_entry"] += any(int(k)>int(t) for k in g["hq"])
    for label,c in groups.items():
        print(first,label,dict(c))


if __name__ == "__main__":
    for first in (81001,81101):
        review(first)
