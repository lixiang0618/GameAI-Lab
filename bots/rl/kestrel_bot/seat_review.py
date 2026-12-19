"""Audit matched seat trials, always from player one's perspective."""
from collections import Counter
from itertools import product
from pathlib import Path
import json


def review(prefix):
    folder = Path("outputs/kestrel/ccnu") / f"{prefix}62001"
    games = {}
    for arm, board, seed in product(("streams6492", "mixed6492"),
                                    ("valley", "forward", "open"), range(62001, 62009)):
        path = folder / f"{arm}-{board}-{seed}.json"
        g = json.loads(path.read_text(encoding="utf8"))
        expected = dict(seed=seed, board=board, seat=1,
                        checkpoint=f"{arm}/batch2048/step3364864.pt")
        if any(g[k] != v for k, v in expected.items()) or g.get("layout", "seat") != prefix:
            raise ValueError(path)
        if max(g["moves"]) > 8192 or g["result"] not in ("win", "loss", "open"):
            raise ValueError(path)
        if g["result"] == "open" and (g["stop"] != "decisions" or max(g["moves"]) != 8192):
            raise ValueError(path)
        games[arm, board, seed] = g
        if g["result"] == "open" or g["position"]["rounds"] == 200:
            print(path.name, g["position"])
    if len(list(folder.glob("*.json"))) != len(games):
        raise ValueError("Unexpected report count")
    print(prefix, "open leaders by units and HP", Counter(
        tuple((a > b) - (a < b) for a, b in (g["position"]["units"], g["position"]["hp"]))
        for g in games.values() if g["result"] == "open"))
    for i in (0, 1):
        print(Counter((k[i], g["result"]) for k, g in games.items()))
    print(Counter((g["result"], g["reason"]) for g in games.values()))
    for label, test in (("4096", lambda g: max(g["moves"]) > 4096),
                        ("200", lambda g: g["position"]["rounds"] >= 200)):
        print(label, Counter("pending" if test(g) else g["result"] for g in games.values()))
    return games


if __name__ == "__main__":
    original = review("seat")
    if Path("outputs/kestrel/ccnu/swapped62001").exists():
        swapped = review("swapped")
        print(Counter((g["result"], swapped[k]["result"]) for k, g in original.items()))
    if Path("outputs/kestrel/ccnu/aligned62001").exists():
        aligned = review("aligned")
        print("original vs aligned", Counter((g["result"], aligned[k]["result"])
                                               for k, g in original.items()))
