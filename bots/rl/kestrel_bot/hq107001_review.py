"""Turn-start HQ occupation on frozen prefixes. A vacancy need not mean a kill."""
from collections import Counter
from pathlib import Path
import json

root = Path("outputs/kestrel/ccnu/test107001")


def classify(g):
    turns = g["turns"]
    assert all(t["rounds"] <= 30 for t in turns)
    lost = g["reason"] == "hq_capture" and g["result"] == "loss"
    for i,t in enumerate(turns):
        if t["enemy"] == 0:
            vacant = any(u["enemy"] > 0 for u in turns[i+1:])
            return ("lost" if lost else "cut" if g["reason"]=="cut" else "other",
                    vacant, t["own"])
    return ("unseen loss" if lost else "unseen", False, None)


if __name__ == "__main__":
    assert len(list(root.glob("*.json"))) == 256
    for name in ("K","B"):
        for tag in ("credit78601","seat106401"):
            games = [json.loads((root/f"{i}-{s}-{name}.json").read_text())[tag]
                     for i in range(107001,107065) for s in (1,2)]
            rows = list(map(classify,games))
            print(name,tag,Counter((a,b) for a,b,c in rows),
                  Counter((a,c<=2) for a,b,c in rows if c is not None),
                  Counter(g["reason"] for g in games))
    replay = root.parent/"test107101"
    if replay.exists():
        assert len(list(replay.glob("*.json"))) == 256
        for name in ("K","B"):
            counts = Counter()
            for path in root.glob(f"*-{name}.json"):
                before = json.loads(path.read_text())
                actions = json.loads((replay/path.name).read_text())
                for key,g in before.items():
                    result, _, distance = classify(g)
                    if distance is None:
                        assert key not in actions
                        continue
                    hits = actions[key]
                    counts[result, "taken" if any(h[3] for h in hits) else "unused" if hits else "none"] += 1
            print(name, counts)
