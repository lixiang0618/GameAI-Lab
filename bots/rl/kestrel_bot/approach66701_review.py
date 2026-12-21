"""Count games, not turns. Compare first approach and first occupation separately."""
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median


def review(first=66701):
    root = Path(f"outputs/kestrel/ccnu/test{first}")
    assert len(list(root.glob("*.json"))) == 192
    for opp in ("B", "K"):
        games = []
        groups = defaultdict(list)
        for seed, board, seat in product(range(first, first+16), ("valley", "forward", "open"), (1, 2)):
            g = json.loads((root / f"{board}-{seed}-{opp}-{seat}.json").read_text())
            assert (g["board"], g["seed"], g["seat"], g["opponent"]) == (board, seed, seat, opp)
            assert g["checkpoint"] == "long65401/batch2048/step3569664.pt"
            games.append(g)
            label = "hq" if g["result"] == "loss" and g["reason"] == "hq_capture" else g["result"]
            rows = [v for _, v in sorted(g["snapshots"].items(), key=lambda p: int(p[0]))]
            for radius in (4, 0):
                for i, row in enumerate(rows):
                    if row["nearest"] <= radius:
                        groups[radius, label, 0].append(row)
                        if i:
                            groups[radius, label, -1].append(rows[i-1])
                        break
        print(opp, Counter((g["board"], g["seat"], g["reason"]) for g in games if g["result"] != "win"))
        for key, cap in (("decisions", 4096), ("decisions", 8192), ("round", 200)):
            print(cap, Counter(g["result"] if g[key] <= cap else "open" for g in games))
        lost = [g for g in games if g["result"] == "loss" and g["reason"] == "hq_capture"]
        print("HQ ahead", sum(g["position"]["hp"][0] > g["position"]["hp"][1] for g in lost))
        print("radius outcome offset n median localHPdiff median globalHPdiff guarded locally_outnumbered")
        for key, rows in sorted(groups.items()):
            print(key, len(rows), median(r["friendly"]-r["enemy"] for r in rows),
                  median(r["balance"] for r in rows), sum(r["guard"] == 1 for r in rows),
                  sum(r["friendly"] < r["enemy"] for r in rows))


if __name__ == "__main__":
    review()
