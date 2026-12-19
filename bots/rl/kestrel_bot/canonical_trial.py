"""Test HQ-based orientation and stable action ordering on paired frozen duels."""
import hashlib
from itertools import product
import json
import torch
from . import encode, play, TERRAIN
from .reflect_eval import undo_clockwise
from .duel import load, duel
from .eval_pool import ordered
from .evaluate import BOARDS
from .swapped_trial import swap
from .train import OUT


class Canonical:
    def __init__(self, policy, sort_edges=True):
        self.sort_edges = sort_edges
        self.policy = policy
        self.digest = hashlib.sha256()
        self.rotation = None

    @torch.no_grad()
    def act(self, game):
        state, actions = encode(game)
        if self.rotation is None:
            board = state[0]
            hq = ((board[TERRAIN.index("h")] == 1) & (board[9] == 1)).nonzero().tolist()
            corners = ([[1, 1]], [[1, 13]], [[13, 13]], [[13, 1]])
            self.rotation = corners.index(hq)
        for _ in range(self.rotation):
            state = undo_clockwise(state)
        board, info, edges = state
        rows = edges.tolist()
        order = list(range(len(rows)))
        if self.sort_edges:
            order.sort(key=rows.__getitem__)
        sorted_edges = edges[order]
        dist, _ = self.policy([(board, info, sorted_edges)])
        i = self.choose(dist)
        self.digest.update(sorted_edges[i].numpy().tobytes())
        play(game, actions[order[i]])
        return state, order[i], None, None

    def choose(self, dist):
        return dist.sample().item()


def run(sort_edges=True, quarter=False):
    torch.set_num_threads(1)
    root = OUT / ("canonical62101" if sort_edges else "unsorted62101")
    if quarter:
        root = OUT / "quarter62201"
    first = 62201 if quarter else 62101
    root.mkdir(exist_ok=False)
    boards = ("valley", "forward", "open")
    for name in boards:
        BOARDS["swap_" + name] = swap(BOARDS[name])
        if quarter:
            BOARDS["cw_" + name] = [list(row) for row in zip(*BOARDS[name][::-1])]
    for arm in ("streams6492", "mixed6492"):
        path = f"{arm}/batch2048/step3364864.pt"
        policy, _ = load(path)

        def pair(board, seed):
            games = []
            for flip in (False, True):
                players = [Canonical(policy, sort_edges) for _ in range(2)]
                name = (("cw_" if quarter else "swap_") + board) if flip else board
                g = duel(*players, seed, 1, 8192, name)
                if any(p.rotation != int(flip) * (1 if quarter else 2) for p in players):
                    raise ValueError(name)
                games.append(dict(g, board=name, hashes=[p.digest.hexdigest() for p in players]))
            return dict(checkpoint=path, games=games, sort_edges=sort_edges)

        jobs = list(product(boards, range(first, first + 4)))
        for (board, seed), report in zip(jobs, ordered(pair, jobs, first), strict=True):
            target = root / f"{arm}-{board}-{seed}.json"
            with target.open("x") as out:
                json.dump(report, out)
            a, b = report["games"]
            print(target.name, a["result"], b["result"], a["hashes"] == b["hashes"], flush=True)
    print("CANONICAL_COMPLETE", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--unsorted", action="store_true")
    mode.add_argument("--quarter", action="store_true")
    args = parser.parse_args()
    run(not args.unsorted, args.quarter)
