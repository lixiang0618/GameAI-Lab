"""Distinguish original unit Seize from a later occupant on the same tile."""
import json
from collections import Counter, defaultdict
from replay108501_review import ROOT


def review():
    root = ROOT / "test110201"
    assert len(list(root.glob("*.json"))) == 128
    groups = defaultdict(Counter)
    for seed in range(110201, 110265):
        for seat in (1, 2):
            game = json.loads((root / f"{seed}-{seat}.json").read_text())
            for kind, r in game["seen"].items():
                assert kind in ("b", "t") and r["turn"] <= 60
                events = r["events"]
                assert all(r["first_step"] <= step <= game["steps"] for step, _, _ in events)
                own = [a for _, uid, a in events if uid == r["uid"]]
                other = [a for _, uid, a in events if uid != r["uid"]]
                phase = "moved" if r["moved"] else "initial" if r["initial"] else "other"
                for group in ((kind, "all"), (kind, phase, tuple(r["alternatives"]))):
                    c = groups[group]
                    c["offers"] += 1
                    c["same"] += "seize" in own
                    c["replacement"] += "seize" in other
                    c["first_" + (own[0] if own else "none")] += 1
    for key, c in sorted(groups.items()):
        print(key, dict(c))


if __name__ == "__main__":
    review()
