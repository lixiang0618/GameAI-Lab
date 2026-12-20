"""Validate paired frozen-policy matches and separate budget effects."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(first):
    root = Path(f"outputs/kestrel/ccnu/history{first}")
    arms = ("streams6492", "mixed6492")
    boards = ("valley", "forward", "open")
    refs = (1815552, 3241984)
    expected = set(product(arms, boards, refs, range(first, first + 4), (1, 2)))
    games = {}
    files = list(root.rglob("duel-*.json"))
    if len(files) != 12:
        raise ValueError("Incomplete report set")
    for path in files:
        r = json.loads(path.read_text(encoding="utf8"))
        arm = path.parent.parent.name
        ref = int(path.name.split("-")[2])
        meta = dict(candidate=f"{arm}/batch2048/step3364864.pt",
                    reference=f"control_v1/step{ref}.pt", first=first, pairs=4,
                    limit=8192, round_limit=None)
        if any(r[k] != v for k, v in meta.items()) or len(r["games"]) != 8:
            raise ValueError(path)
        for g in r["games"]:
            key = arm, r["board"], ref, g["seed"], g["seat"]
            if key in games or max(g["moves"]) > 8192:
                raise ValueError(key)
            games[key] = g
    if games.keys() != expected:
        raise ValueError("Unpaired schedule")
    print("paired vs 3241984", Counter(
        tuple(games[a, b, 3241984, s, p]["result"] for a in arms)
        for b, s, p in product(boards, range(first, first + 4), (1, 2))))
    print("at boundary", Counter(g["position"]["rounds"] for g in games.values()
                                 if g["position"]["rounds"] == 200))
    for i in (0, 1, 2, 4):
        print(Counter((k[i], g["result"]) for k, g in games.items()))
    print(Counter((k[0], k[2], g["result"]) for k, g in games.items()))
    for label, condition in [("4096", lambda g: max(g["moves"]) <= 4096),
                             ("200", lambda g: g["position"]["rounds"] < 200),
                             ("8192", lambda g: True)]:
        print(label, Counter(g["result"] if condition(g) else "pending"
                             for g in games.values()))
    print(Counter((g["result"], g["reason"]) for g in games.values()))
    for k, g in games.items():
        if g["result"] != "win":
            print(k, g["result"], g["position"])


if __name__ == "__main__":
    review(61701)
