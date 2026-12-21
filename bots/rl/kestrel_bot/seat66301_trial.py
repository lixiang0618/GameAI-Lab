"""Frozen same-policy seat control. Only the sampling streams swap sides."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

BOARDS = ("valley", "forward", "open")
MODELS = ("long65401", "credit65501", "base65801", "retry65801")
FIRST = 66301
JOBS = tuple(product(range(FIRST, FIRST+8), BOARDS, MODELS, (0, 1)))


def streams(seed, board, swap):
    base = seed*100 + BOARDS.index(board)*10
    return [base + swap, base + 1 - swap]


def play_all():
    import torch
    from .duel import duel, load
    from .eval_pool import ordered
    from .independent_trial import Independent
    from .train import OUT

    torch.set_num_threads(1)
    nets = {m: load(f"{m}/batch2048/step3569664.pt")[0] for m in MODELS}
    root = OUT / "test66301"
    root.mkdir(exist_ok=False)

    def play(seed, board, model, swap):
        ids = streams(seed, board, swap)
        actors = [Independent(nets[model], True, s) for s in ids]
        g = duel(*actors, seed, 1, 16384, board)
        assert g["moves"] == [a.steps for a in actors]
        return dict(g, model=model, board=board, swap=swap, streams=ids)

    for g in ordered(play, JOBS, FIRST):
        path = root / "{board}-{seed}-{model}-{swap}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out, allow_nan=False)
        print(path.name, g["result"], flush=True)
    print("TEST_COMPLETE")


def review(root):
    rows = {}
    for p in root.glob("*.json"):
        g = json.loads(p.read_text())
        key = g["seed"], g["board"], g["model"], g["swap"]
        assert key not in rows and g["seat"] == 1
        assert g["streams"] == streams(key[0], key[1], key[3])
        assert g["result"] in ("win", "loss", "open", "draw")
        assert (g["stop"] is None) == (g["result"] != "open")
        rows[key] = g
    assert rows.keys() == set(JOBS)
    for board, model in product(BOARDS, MODELS):
        group = [g for k,g in rows.items() if k[1:3] == (board,model)]
        for cap in (4096,8192,16384,200):
            print(board, model, cap, Counter(g["result"] if
                  (g["round"] if cap == 200 else max(g["moves"])) <= cap else "open"
                  for g in group))
        print("seat 1 paired", Counter(tuple(rows[s,board,model,i]["result"] for i in (0,1))
                                       for s in range(FIRST,FIRST+8)))


if __name__ == "__main__":
    import sys
    if "--review" in sys.argv:
        review(Path("outputs/kestrel/ccnu/test66301"))
    else:
        play_all()
