"""Contrast terminal counts and seat exposure by training quarter."""
import json
from collections import Counter
from pathlib import Path
from segment64001_review import coverage

coverage("extend64201")
root = Path("outputs/kestrel/ccnu/extend64201/batch2048")
rows = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
tails = [None]*4
for start in range(0, 80, 20):
    steps, outcomes = Counter(), Counter()
    for row in rows[start:start+20]:
        for i, lane in enumerate(row["lanes"]):
            if tails[i]:
                steps[tails[i]["seat"]] -= tails[i]["age"]
            for g in lane["completed"]:
                if g["result"] == "open":
                    assert g["age"] == 8192 and g["reason"] == "training_budget"
                steps[g["seat"]] += g["age"]
                outcomes[g["seat"], g["result"]] += 1
            tails[i] = lane if lane["cut"] else None
            if tails[i]:
                steps[lane["seat"]] += lane["age"]
    assert sum(steps.values()) == 40960
    print(start+20, steps, outcomes)
