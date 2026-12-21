"""Check paired diagnostic replays against unchanged frozen games."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median


def review(first=66801, archive=66901):
    root = Path("outputs/kestrel/ccnu")
    for folder in (first, archive):
        assert len(list((root / f"test{folder}").glob("*.json"))) == 192
    counts, flips, windows, mass = Counter(), Counter(), Counter(), []
    for seed, board, seat, opp in product(range(first, first+16), ("valley", "forward", "open"), (1, 2), ("B", "K")):
        name = f"{board}-{seed}-{opp}-{seat}.json"
        a, b = [json.loads((root / f"test{x}" / name).read_text()) for x in (first, archive)]
        for g in (a, b):
            assert (g["seed"], g["board"], g["seat"], g["opponent"]) == (seed, board, seat, opp)
            assert g["checkpoint"] == "long65401/batch2048/step3569664.pt"
            g.pop("seconds")
        events = [(t, r) for t, r in b["snapshots"].items() if "probe" in r]
        assert len(events) <= 1
        if not events:
            assert a == b, name
            counts[opp, "unchanged"] += 1
        else:
            t, r = events[0]
            p = r["probe"]
            assert p["alternative"][0] == 1 and 0 <= p["mass"] <= 1
            assert r["entered"] and r["can_enter"] and a["snapshots"][t]["can_enter"], name
            for k in ("nearest", "friendly", "enemy", "guard", "balance"):
                assert r[k] == a["snapshots"][t][k], name
            def prefix(g):
                return {i: v for i, v in g["snapshots"].items() if int(i) < int(t)}
            assert prefix(a) == prefix(b), name
            mass.append(p["mass"])
            counts[opp, "same" if p["original"] == p["alternative"] else "changed"] += 1
        def outcome(g):
            return g["result"] if g["result"] != "loss" else g["reason"]
        counts[opp, outcome(a), outcome(b)] += 1
        if a["result"] != b["result"]:
            flips[opp, board, seat, b["result"]] += 1
        for i, g in enumerate((a, b)):
            for key, limit in (("decisions", 4096), ("decisions", 8192), ("round", 200)):
                windows[limit, i, g["result"] if g[key] <= limit else "open"] += 1
    print(counts, flips, windows, median(mass), sep="\n")


if __name__ == "__main__":
    review()
