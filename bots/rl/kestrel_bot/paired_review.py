"""Validate matched 4096-step Valley/mirror reports, separating training and inference."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median

ROOT = Path("outputs/kestrel/ccnu")
CONDITIONS = (("valley", "hq"), ("mirror", "hq"), ("mirror", "reflected"))


def reports(arm, first, steps=3323904, branch="control_v1"):
    root = ROOT / arm / branch
    out = {}
    for board, mode in CONDITIONS:
        runs = {}
        for path in (root / f"{mode}-{steps}-{first}").glob(f"{board}-*.json"):
            game = json.loads(path.read_bytes())
            key = (game["opponent"], game["seed"], game["seat"])
            if (key in runs or game["board"] != board
                    or game["checkpoint"] != f"{arm}/{branch}/step{steps}.pt"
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


def paired_tempo(a, b):
    """Compare closing speed only on shared wins and report lost opportunities separately."""
    if a.keys() != b.keys():
        raise ValueError("Mismatched games")
    shared = [k for k in a if a[k]["result"] == b[k]["result"] == "win"]
    changes = [b[k]["decisions"] - a[k]["decisions"] for k in shared]
    return dict(shared=len(shared), faster=sum(d < 0 for d in changes),
                median_delta=median(changes) if changes else None,
                lost_wins=sum(a[k]["result"] == "win" and b[k]["result"] != "win" for k in a),
                gained_wins=sum(a[k]["result"] != "win" and b[k]["result"] == "win" for k in a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=57701)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--threat", action="store_true")
    group.add_argument("--tempo", action="store_true")
    group.add_argument("--credit", action="store_true")
    args = parser.parse_args()
    if args.credit:
        base = reports("threat6492/ordinary", args.first, 3364864)
        aligned = reports("credit6492/ordinary", args.first, 3364864)
    elif args.tempo:
        base = reports("threat6492/ordinary", args.first, 3364864)
        aligned = reports("tempo6492/ordinary", args.first, 3364864, "tempo_v1")
    elif args.threat:
        base, aligned = (reports(f"threat6492/{arm}", args.first, 3364864)
                         for arm in ("ordinary", "threat"))
    else:
        base, aligned = (reports(arm, args.first) for arm in ("defense6412", "aligned6412"))
    for condition in CONDITIONS:
        a, b = base[condition], aligned[condition]
        print(condition, summarize(a), summarize(b))
        if args.tempo or args.credit:
            print(paired_tempo(a, b))
        print(Counter((a[k]["result"], b[k]["result"]) for k in a))
