"""Order first observed HQ intrusion and confirmed two-turn HP deficit."""
from collections import Counter, defaultdict
from control80701_review import ROOT, json, product


def review(first=81001):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json"))) == 64
    for start in (0, 5):
        groups = defaultdict(Counter)
        for seed,seat in product(range(first,first+32),(1,2)):
            row = json.loads((root/f"{seed}-forward-{seat}.json").read_text())
            assert row["board"] == "forward" and len(row["games"]) == 5
            for g in row["games"].values():
                assert (g["seed"],g["seat"],g["opponent"]) == (seed,seat,"K")
                assert set(g["forces"]) == set(g["local"])
                behind = {int(t) for t,v in g["forces"].items()
                          if int(t)>=start and v["hp"][0]<v["hp"][1]}
                hp = min((t for t in behind if t-1 in behind),default=None)
                hq = min(map(int,g["hq"]),default=None)
                if hp is None:
                    event = "none" if hq is None else "hq_only"
                elif hq is None:
                    event = "hp_only"
                else:
                    event = "hp_first" if hp<hq else "hq_first" if hp>hq else "same"
                label = g["result"] if g["result"]!="loss" else g["reason"]
                groups[seat,label][event] += 1
                if g["result"]=="loss" and g["round"]<=30:
                    groups[seat,"early"][event] += 1
        for k,v in sorted(groups.items()):
            print(start,k,sum(v.values()),dict(v))


if __name__ == "__main__":
    review()
