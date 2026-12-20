"""Count actual learner decisions from finished episodes and four unfinished tails."""
from stream_review import audit, ROOT
from collections import Counter
import json

for arm in ("streams6492", "balanced63901"):
    audit(4, arm)
    rows = list(map(json.loads, (ROOT / arm / "batch2048/metrics.jsonl").read_text().splitlines()))
    steps, outcomes = Counter(), Counter()
    for row in rows:
        for i, lane in enumerate(row["lanes"]):
            assert lane["continuation_limit"] == 8192
            if arm == "balanced63901":
                assert all(g["seat"] == 1+i%2 for g in [lane, *lane["completed"]])
            for g in lane["completed"]:
                steps[g["seat"]] += g["age"]
                outcomes[g["seat"], g["result"], g["reason"]] += 1
            if row is rows[-1] and lane["cut"]:
                steps[lane["seat"]] += lane["age"]
    assert sum(steps.values()) == 40960
    if arm == "balanced63901":
        assert steps[1] == steps[2]
    print(arm, steps, outcomes)
