"""Check the complete prospective denominator before estimating simultaneous bounds."""
import json
import sys
from math import log, sqrt, isfinite
from itertools import product
from replay108501_review import ROOT


def review(control=False):
    root = ROOT / "test109101"
    keys = ("hq107701", "hq108101")
    first = 109101
    if control:
        root = ROOT / "test109301"
        keys = ("credit78601", "credit78301")
        first = 109301
    rows = {}
    for seed, seat, key in product(range(first, first + 128), (1, 2), keys):
        row = json.loads((root / f"{seed}-{seat}-{key}.json").read_text())
        rows[seed, seat, key] = row
        if row["eligible"]:
            assert 0 < row["durability"] <= row["attacker_hp"]
            assert row["contact"] <= row["rounds"] <= 30
            assert row["draws"] == 128 and 0 <= row["losses"] <= 128 and isfinite(row["value"])
    assert len(list(root.glob("*.json"))) == len(rows) == 512
    total = sum(r["eligible"] for r in rows.values())
    for key in keys:
        group = [r for (_, _, k), r in rows.items() if k == key]
        hits = [r for r in group if r["eligible"]]
        print(key, len(group), "contact", sum(r["contact"] is not None for r in group),
              "eligible", len(hits), "missed", sum(r.get("missed_capture", False) for r in group))
        for original in (False, True):
            subset = [r for r in hits if r["original_loss"] == original]
            above = 0
            for r in subset:
                lower = max(0, r["losses"]/128 - sqrt(log(total/.05)/256))
                above += r["value"] > 2 - 4*lower
            print("original loss", original, len(subset), "upper exceeded", above,
                  "resampled losses", sum(r["losses"] for r in subset), "/", len(subset)*128)


if __name__ == "__main__":
    review("--control" in sys.argv)
