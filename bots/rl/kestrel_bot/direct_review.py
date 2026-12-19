"""Audit direct matched duels. Scores are from streams' perspective."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path


def load(first):
    root = Path(f"outputs/kestrel/ccnu/direct{first}")
    games = {}
    paths = list(root.rglob("duel-*.json"))
    if len(paths) != 3:
        raise ValueError("Expected three maps")
    for path in paths:
        report = json.loads(path.read_text(encoding="utf8"))
        expected = dict(first=first, pairs=8, limit=8192, round_limit=None,
                        candidate="streams6492/batch2048/step3364864.pt",
                        reference="mixed6492/batch2048/step3364864.pt")
        if any(report[k] != v for k, v in expected.items()) or len(report["games"]) != 16:
            raise ValueError(path)
        for g in report["games"]:
            key = report["board"], g["seed"], g["seat"]
            if key in games or max(g["moves"]) > 8192 or g["result"] not in ("win", "loss", "open"):
                raise ValueError(key)
            games[key] = g
    if set(games) != set(product(("valley", "forward", "open"), range(first, first+8), (1, 2))):
        raise ValueError("Schedule mismatch")
    return games


def review(batches):
    games = {}
    for first in batches:
        batch = load(first)
        if games.keys() & batch.keys():
            raise ValueError("Overlapping seeds")
        games.update(batch)
    for i in (0, 2):
        print(Counter((key[i], g["result"]) for key, g in games.items()))
    print(Counter((g["result"], g["reason"]) for g in games.values()))
    print("paired", Counter((g["result"], games[b, s, 2]["result"])
                            for (b, s, p), g in games.items() if p == 1))
    for name, cut in (("4096", lambda g: max(g["moves"]) > 4096),
                      ("200", lambda g: g["position"]["rounds"] >= 200)):
        print(name, Counter("pending" if cut(g) else g["result"] for g in games.values()))
    for key, g in games.items():
        if g["result"] == "open" or g["position"]["rounds"] == 200:
            print(key, g["result"], g["position"], g["moves"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", nargs="+", type=int)
    review(parser.parse_args().first)
