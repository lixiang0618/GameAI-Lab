"""Audit action and round budgets on the same frozen trajectories."""
import json
from collections import Counter
from itertools import product
from pathlib import Path


def review(first, native=False):
    root = Path("outputs/kestrel/ccnu") / (f"native{first}" if native else f"long{first}")
    games = []
    expected = [f"{arm}/batch2048/step3364864.pt" for arm in ("streams6492", "mixed6492")]
    if first in (62401, 62501):
        expected[1] = "control_v1/step3241984.pt"
    for board, seed, seat in product(("valley", "open", "forward"), range(first, first+8), (1, 2)):
        path = root / f"{board}-{seed}-{seat}.json"
        g = json.loads(path.read_text())
        if (g["board"], g["seed"], g["seat"], g["checkpoints"]) != (board, seed, seat, expected):
            raise ValueError(path)
        if max(g["moves"]) > 16384 or not g["trace"]:
            raise ValueError(path)
        if g.get("sort_edges", True) == native:
            raise ValueError(path)
        games.append(g)
    if len(list(root.glob("*.json"))) != len(games):
        raise ValueError(root)
    for cap in (4096, 8192, 16384):
        print(cap, Counter(g["result"] if max(g["moves"]) <= cap else "open" for g in games))
    print(200, Counter(g["result"] if g["position"]["rounds"] < 200 else "open" for g in games))
    for key in ("seat", "board", "reason"):
        print(Counter((g[key], g["result"]) for g in games))
    for g in games:
        if max(g["moves"]) > 8192 or g["position"]["rounds"] == 200:
            print(g["board"], g["seed"], g["seat"], g["result"], g["moves"],
                  max((p for p in g["trace"] if max(p["moves"]) <= 8192), key=lambda p: sum(p["moves"])),
                  g["position"])


    return [g["result"] for g in games]


if __name__ == "__main__":
    review(62301)
    if Path("outputs/kestrel/ccnu/long62401").exists():
        ordered = review(62401)
        if Path("outputs/kestrel/ccnu/native62401").exists():
            print("sorted vs native", Counter(zip(ordered, review(62401, True), strict=True)))
    if Path("outputs/kestrel/ccnu/long62501").exists():
        print("replication")
        print(Counter(zip(review(62501), review(62501, True), strict=True)))
