"""Check frozen batch-1 reports without importing the training runtime."""
from collections import Counter
import json
from pathlib import Path

BOTS = ("AdvancedBot", "MasterBot", "K", "B")


def review(data):
    games = data["games"]
    first = {"gate": 2011, "repeat": 3011}[data["mode"]]
    expected = {(bot, seed, seat) for bot in BOTS
                for seed in range(first, first + 10) for seat in (1, 2)}
    actual = {(g["opponent"], g["seed"], g["seat"]) for g in games}
    if (actual != expected or len(games) != len(expected) or data["limit"] != 4096
            or data["board"] != "valley" or data["first_seed"] != first
            or data["round_limit"] is not None or data["count_power"]):
        raise ValueError("Incompatible formal batch")
    counts = Counter(g["result"] for g in games)
    wins = Counter(g["opponent"] for g in games if g["result"] == "win")
    passed = counts["win"] >= 56 and counts["open"] <= 4 and min(wins[b] for b in BOTS) >= 12
    if set(counts) - {"open", "loss", "draw", "win"} or passed != data["passed"]:
        raise ValueError("Inconsistent outcomes")
    pending = [g for g in games if g["result"] == "open"]
    defeats = [g for g in games if g["result"] == "loss"]

    def leading(game):
        pos = game["position"]
        return all(pos[k][0] > pos[k][1] for k in ("hp", "units"))

    return dict(passed=passed, results=counts, wins=wins,
                open_ahead=sum(map(leading, pending)),
                open_second=sum(g["seat"] == 2 for g in pending),
                loss_reasons=Counter(g["reason"] for g in defeats),
                hq_loss_ahead=sum(leading(g) for g in defeats if g["reason"] == "hq_capture"))


if __name__ == "__main__":
    for path in sorted(Path("outputs/kestrel/ccnu/formal56101").rglob("*-batch1.json")):
        print(path, json.dumps(review(json.loads(path.read_bytes()))))
