"""Replay league selection probabilities and account for all sampled decisions."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from credit_review import review


def verify(rows, choices, adaptive):
    scores = defaultdict(list)
    exposure = Counter()
    starts = Counter()
    active = None
    cursor = 0
    recent = "step3323904.pt"
    for i, row in enumerate(rows):
        if i and (row["update"] - 1) % 20 == 0:
            recent = rows[i-1]["archive"]
        versions = {"step1815552.pt", "step3241984.pt", "step3323904.pt", recent}
        weights = {}
        for v in versions:
            p = (1 + sum(scores[v])) / (2 + len(scores[v]))
            weights[v] = .05 + (1-p)**2 if adaptive else 1.
        games = row["completed"] + ([row] if row["cut"] else [])
        for game in games:
            if active is None:
                choice = choices[cursor]
                cursor += 1
                active = choice["chosen"]
                probs = choice["probabilities"]
                if (choice["game"] != cursor or active not in versions or set(probs) != versions
                        or any(not math.isclose(probs[v], w/sum(weights.values()))
                               for v, w in weights.items())):
                    raise ValueError(f"Bad draw {cursor}")
                starts[active] += 1
            if game["version"] != active:
                raise ValueError("Opponent changed mid-game")
            exposure[active] += game["segment"]["steps"]
            if "result" in game:
                active = None
        # The trainer observes results after collecting the whole update.
        for game in row["completed"]:
            if game["result"] != "open":
                scores[game["version"]].append({"win":1, "draw":.5, "loss":0}[game["result"]])
    if cursor != len(choices) or sum(exposure.values()) != 512*len(rows):
        raise ValueError("Incomplete exposure")
    return starts, exposure


if __name__ == "__main__":
    for arm in ("uniform", "pfsp"):
        root = Path("outputs/kestrel/ccnu/pool6492") / arm / "control_v1"
        review(root, .995)
        rows, choices = (list(map(json.loads, (root/name).read_text().splitlines()))
                         for name in ("metrics.jsonl", "choices.jsonl"))
        print(arm, verify(rows, choices, arm == "pfsp"))
