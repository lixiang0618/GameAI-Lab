"""Audit sparse matched forks without importing the game or running training."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import pstdev


def review(root, lam):
    rows = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
    hashes = json.loads((root / "audit6572.json").read_bytes())
    if len(rows) != 80 or len(hashes) != 80:
        raise ValueError("Incomplete experiment")
    games = []
    age = 0
    for i, row in enumerate(rows, 6493):
        path = root / row["archive"]
        if (row["update"] != i or row["steps"] != i * 512 or row["gae_lambda"] != lam
                or row["reward_mode"] != "control_v1" or row["continuation_limit"] != 8192
                or not row["device"].startswith("cuda") or not math.isfinite(row["loss"])
                or path.name != f"step{i*512}.pt"
                or sha256(path.read_bytes()).hexdigest() != hashes[row["archive"]]):
            raise ValueError(f"Invalid update {i}")
        completed = row["completed"]
        reward = sum({"win": 2, "loss": -2, "draw": -1, "open": -1}[g["result"]]
                     for g in completed)
        age += 512 - sum(g["age"] for g in completed)
        if (reward != row["reward_sum"] or row["reward_nonzero"] != len(completed)
                or age != (row["age"] if row["cut"] else 0)):
            raise ValueError(f"Settlement mismatch {i}")
        games.extend(completed)
    print(root, Counter((g["group"], g["result"]) for g in games))
    for terminal in (False, True):
        losses = [r["loss"] for r in rows if bool(r["completed"]) == terminal]
        print("terminal", terminal, "updates", len(losses), "loss_sd",
              round(pstdev(losses), 4) if losses else None)


if __name__ == "__main__":
    for arm, lam in (("threat6492", .995), ("credit6492", .999)):
        review(Path("outputs/kestrel/ccnu") / arm / "ordinary/control_v1", lam)
