"""Validate matched 4096-step Valley/mirror reports, separating training and inference."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

ROOT = Path("outputs/kestrel/ccnu")
CONDITIONS = (("valley", "hq"), ("mirror", "hq"), ("mirror", "reflected"))


def reports(arm, first):
    root = ROOT / arm / "control_v1"
    out = {}
    for board, mode in CONDITIONS:
        runs = {}
        for path in (root / f"{mode}-3323904-{first}").glob(f"{board}-*.json"):
            game = json.loads(path.read_bytes())
            key = (game["opponent"], game["seed"], game["seat"])
            if (key in runs or game["board"] != board
                    or game["checkpoint"] != f"{arm}/control_v1/step3323904.pt"
                    or game.get("reflected", False) != (mode == "reflected")
                    or not 0 < game["decisions"] <= 4096
                    or game["result"] not in {"win","draw","loss","open"}
                    or (game["result"] == "open" and game["decisions"] != 4096)):
                raise ValueError(path)
            runs[key] = game
        if set(runs) != set(product("KB", range(first, first + 4), (1, 2))):
            raise ValueError(f"Incomplete {arm} {board} {mode}")
        out[board, mode] = runs
    return out


def summarize(rows):
    games = list(rows.values())
    counts = Counter(g["result"] for g in games)
    counts["hq_loss"] = sum(g["result"] == "loss" and g["reason"] == "hq_capture" for g in games)
    counts["open_ahead"] = sum(g["result"] == "open" and g["position"]["hp"][0] > g["position"]["hp"][1]
                               for g in games)
    counts["over_200"] = sum(g["round"] > 200 for g in games)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=57701)
    first = parser.parse_args().first
    base, aligned = (reports(arm, first) for arm in ("defense6412", "aligned6412"))
    for condition in CONDITIONS:
        a, b = base[condition], aligned[condition]
        print(condition, summarize(a), summarize(b))
        print(Counter((a[k]["result"], b[k]["result"]) for k in a))
