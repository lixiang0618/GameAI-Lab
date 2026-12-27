"""Audit terminal feedback by actual completed opponent, never rollout tail."""
from collections import Counter
import json
from pathlib import Path


def review(root, start):
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == list(range(start+1, start+81))
    games = [g for r in rows for g in r["completed"]]
    assert len(games) == sum(r["reward_nonzero"] for r in rows)
    assert sum(dict(win=2, loss=-2, open=-1)[g["result"]] for g in games) == sum(
        r["reward_sum"] for r in rows)
    print(root, Counter((g["version"].split("/")[-1], g["result"]) for g in games))


if __name__ == "__main__":
    base = Path("outputs/kestrel/ccnu")
    review(base / "anchor6332/anchor_v1/control_v1", 6332)
    review(base / "defense6412/control_v1", 6412)

TRIALS = ("mixk70001", "mixk70301", "pair77501", "pair77801",
          "credit78301", "credit78601", "cap79101")


def parallel(path):
    # Replay seat allocation only. Historical durations are held fixed.
    budgets = [Counter() for _ in range(4)]
    steps = 3323904
    exposure, results = Counter(), Counter()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        before = exposure.total()
        for i, lane in enumerate(row["lanes"]):
            assert lane["reward_nonzero"] == len(lane["completed"])
            for game in lane["completed"]:
                if game["version"] == "step3241984.pt":
                    b = budgets[i]
                    chosen = min((1+i%2, 2-i%2), key=lambda seat: b[seat])
                    b[chosen] += game["age"]
                key = game["version"], game["seat"]
                exposure[key] += game["segment"]["steps"]
                results[key, game["result"]] += 1
            if lane["retained"]:
                exposure[lane["version"], lane["seat"]] += lane["segment"]["steps"]
        assert exposure.total() - before == row["steps"] - steps, (path, row["block"])
        steps = row["steps"]
    assert exposure.total() == 245760
    print(path.parent.parent.name, path.parent.name, end=" ")
    for seat in (1, 2):
        key = "step3241984.pt", seat
        w, l, o = (results[key, outcome] for outcome in ("win", "loss", "open"))
        print(seat, exposure[key], (w, l, o), round(10000*(w+l)/exposure[key], 2), end=" | ")
    for i, lane in enumerate(row["lanes"]):
        if lane["retained"] and lane["version"] == "step3241984.pt":
            b = budgets[i]
            chosen = min((1+i%2, 2-i%2), key=lambda seat: b[seat])
            b[chosen] += lane["age"]
    total = sum(budgets, Counter())
    original = [exposure["step3241984.pt", seat] for seat in (1, 2)]
    assert total.total() == sum(original)
    print("replay", total[1], total[2], end=" ")
    print("all", sum(n for (_, outcome), n in results.items() if outcome in ("win", "loss")))


if __name__ == "__main__":
    for trial in TRIALS:
        for path in sorted((base / trial).glob("*/metrics.jsonl")):
            parallel(path)
