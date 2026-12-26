"""First observed enemy within Manhattan radius four of friendly HQ."""
from collections import Counter, defaultdict
from control80701_review import ROOT, json, product


def review(first):
    root = ROOT/f"test{first}"
    assert 'TEST_COMPLETE' in root.with_suffix('.log').read_text().splitlines()
    assert len(list(root.glob('*.json'))) == 64
    leads = defaultdict(list)
    groups = defaultdict(Counter)
    for seed, seat in product(range(first,first+32), (1,2)):
        row = json.loads((ROOT/f"test{first}/{seed}-forward-{seat}.json").read_text())
        assert row["board"] == "forward" and len(row["games"]) == 5
        for g in row["games"].values():
            assert (g["seed"],g["seat"],g["opponent"]) == (seed,seat,"K")
            label = "win" if g["result"] == "win" else g["reason"]
            c = groups[label]
            c["total"] += 1
            if g["hq"]:
                h = g["hq"]
                entry = h[min(h,key=int)]
                c["entered"] += 1
                c["first_offer"] += entry["offered"] > 0
                c["first_attack"] += entry["attacks"] > 0
                c["ever_offer"] += any(r["offered"] for r in h.values())
                c["ever_attack"] += any(r["attacks"] for r in h.values())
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
                    if nxt["nearest"] < v["nearest"]:
                        stage = "occupied" if nxt["nearest"] == 0 else "approaching"
                        leads[label,stage].append(g["round"]-int(t)-2)
            c["on_hq"] += v["nearest"] == 0
            c["later_entry"] += any(int(k)>int(t) for k in g["hq"])
    print(first,dict(leads))
    for label,c in groups.items():
        print(first,label,dict(c))


if __name__ == "__main__":
    for first in (81001,81101,81201):
        review(first)
