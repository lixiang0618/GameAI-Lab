"""Follow the original occupant into its next turn, including attrition."""
from collections import Counter, defaultdict
import json
from replay108501_review import ROOT


def review():
    root = ROOT / "test110301"
    assert len(list(root.glob("*.json"))) == 128
    groups = defaultdict(Counter)
    for seed in range(110301, 110365):
        for seat in (1, 2):
            game = json.loads((root / f"{seed}-{seat}.json").read_text())
            for kind, r in game["seen"].items():
                assert r["turn"] <= 60
                started = any(a == "seize" and u == r["uid"] for _, u, a in r["events"])
                nxt = r.get("next")
                c = groups[kind, started]
                c["total"] += 1
                if not nxt:
                    assert game["ended"]
                    c["ended"] += 1
                    continue
                assert nxt["turn"] > r["turn"]
                if not nxt["present"]:
                    c["away" if nxt["alive"] else "dead"] += 1
                elif nxt["owned"]:
                    c["already owned"] += 1
                elif "seize" not in nxt["options"]:
                    c["no offer"] += 1
                else:
                    own = [a for _, uid, a in nxt["events"] if uid == r["uid"]]
                    c["offered"] += 1
                    c["selected"] += "seize" in own
                    groups[kind, started, tuple(nxt["options"])][own[0] if own else "none"] += 1
    for k, v in sorted(groups.items()):
        print(k, dict(v))


if __name__ == "__main__":
    review()
