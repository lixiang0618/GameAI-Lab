"""Paired training-seed comparison. Only complete archives enter the report."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

ROOT = Path("outputs/kestrel/ccnu")
BOARDS = ("valley", "forward", "open")
MODELS = ("control", "credit")


def read(archives, branches, starts):
    seeds = [s for start in starts for s in range(start, start+8)]
    keys = set(product(seeds, BOARDS, (1, 2), ("old", "segment")))
    games = {m: {} for m in MODELS}
    for archive in archives:
        for p in (ROOT / f"test{archive}").glob("*.json"):
            g = json.loads(p.read_text())
            key = tuple(g[k] for k in ("seed", "board", "seat", "opponent"))
            m = g["model"]
            assert key in keys and key not in games[m]
            assert g["base"] == key[0]*100 + BOARDS.index(key[1])*10
            assert g["paths"][m] == branches[MODELS.index(m)] + "/batch2048/step3569664.pt"
            assert g["paths"][key[3]] == {"old": "control_v1/step3241984.pt",
                "segment": "segment64001/batch2048/step3364864.pt"}[key[3]]
            assert len(g["moves"]) == 2 and max(g["moves"]) <= 16384
            games[m][key] = g
    for m, rows in games.items():
        assert rows.keys() == keys, (m, len(rows), len(keys))
    return games


def report(games):
    for m, rows in games.items():
        for cap in (4096, 8192, 16384, 200):
            print(m, cap, Counter(g["result"] if
                (g["round"] if cap == 200 else max(g["moves"])) <= cap else "open"
                for g in rows.values()))
        print(m, "map by seat", Counter((g["board"], g["seat"]) for g in rows.values()
                                         if g["result"] == "win"))
        for field in ("seat", "board", "opponent"):
            print(m, field, Counter(g[field] for g in rows.values() if g["result"] == "win"))
    a, b = (games[m] for m in MODELS)
    pairs = Counter((a[k]["result"], b[k]["result"]) for k in a)
    net = Counter()
    for k in a:
        net[k[0]] += (b[k]["result"] == "win") - (a[k]["result"] == "win")
    print(pairs, "seed +/-/tie", Counter((x > 0)-(x < 0) for x in net.values()))
    return net


if __name__ == "__main__":
    starts = (65501, 65601, 65801)
    original = read((65501, 65601, 65901), ("long65401", "credit65501"), starts)
    repeat = read((66001, 65801), ("base65801", "retry65801"), starts)
    x, y = report(original), report(repeat)
    print("Both positive", sum(x[s] > 0 and y[s] > 0 for s in x))
