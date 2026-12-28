"""Compare per-candidate probability relative to uniform on identical first offers."""
from statistics import median
from collections import Counter
from replay108501_review import ROOT
import json


def review():
    root = ROOT / "test110001"
    assert len(list(root.glob("*.json"))) == 128
    samples = {(seed, seat): json.loads((root / f"{seed}-{seat}.json").read_text())
               for seed in range(110001, 110065) for seat in (1, 2)}
    for kind in ("b", "t"):
        rows = {key: r["seen"][kind] for key, r in samples.items() if kind in r["seen"]}
        print(kind, len(rows), "distinct seeds", len({k[0] for k in rows}),
              "seat", Counter(k[1] for k in rows), "selected", sum(r["selected"] for r in rows.values()))
        if not rows:
            continue
        for r in rows.values():
            assert r["turn"] <= 60 and r["choices"] >= 2 and len(r["p"]) == 8
            assert all(0 <= p <= 1 for p in r["p"].values())
        print("neutral", sum(r["neutral"] for r in rows.values()), "median turn",
              median(r["turn"] for r in rows.values()))
        for step in next(iter(rows.values()))["p"]:
            ratios = [r["p"][step]*r["choices"] for r in rows.values()]
            print(step, median(ratios), "above uniform", sum(v > 1 for v in ratios))
        print("paired decreases 236544 to 543744",
              sum(r["p"]["543744"] < r["p"]["236544"] for r in rows.values()))


if __name__ == "__main__":
    review()
