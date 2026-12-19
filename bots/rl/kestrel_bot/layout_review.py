"""Audit the frozen 61601 layout trial without loading torch."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(root):
    arms = ("streams6492", "mixed6492")
    boards = ("valley", "forward", "open")
    bots = ("AdvancedBot", "MasterBot", "K")
    jobs = product(arms, boards, bots, range(61601, 61605), (1, 2))
    rows = []
    for arm, board, bot, seed, seat in jobs:
        path = root / arm / f"{board}-{bot}-{seed}-{seat}.json"
        r = json.loads(path.read_text(encoding="utf8"))
        expected = dict(checkpoint=f"{arm}/batch2048/step3364864.pt",
                        board=board, opponent=bot, seed=seed, seat=seat)
        if any(r[k] != v for k, v in expected.items()) or not 0 < r["decisions"] <= 8192:
            raise ValueError(path)
        rows.append(r)
        if r["result"] != "win":
            print(path.name, arm, r["reason"], r["position"])
    if len(list(root.rglob("*.json"))) != len(rows):
        raise ValueError("Extra reports")
    for board in boards:
        group = [r for r in rows if r["board"] == board]
        print(board, Counter(r["result"] if r["decisions"] <= 4096 else "pending"
                             for r in group), Counter(r["result"] for r in group),
              "over 200 rounds", sum(r["completed_rounds"] > 200 for r in group))
    print(Counter((r["opponent"], r["result"], r["reason"]) for r in rows))


if __name__ == "__main__":
    review(Path("outputs/kestrel/ccnu/layout61601"))
