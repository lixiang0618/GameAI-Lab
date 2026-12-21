"""Trace local forces at first decision each turn without modifying play."""
import json
from itertools import product

import torch

from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


class Approach(HQTrace):
    def __init__(self, policy):
        super().__init__(policy)
        self.snapshots = {}

    def act(self, game):
        turn = game.turn_number
        decision = super().act(game)
        if turn not in self.snapshots:
            board = decision[0][0]
            owner = board[20].flatten()
            hp = board[21].flatten() * 20
            if not self.snapshots:
                i = torch.arange(225)
                self.distance = (i // 15 - self.hq // 15).abs() + (i % 15 - self.hq % 15).abs()
            near = self.distance <= 4
            enemies = owner < 0
            self.snapshots[turn] = dict(
                nearest=int(self.distance[enemies].min()) if enemies.any() else 99,
                friendly=float(hp[near & (owner > 0)].sum()),
                enemy=float(hp[near & enemies].sum()),
                balance=float((hp * owner).sum()),
                guard=int(owner[self.hq]))
        return decision


def run(observer=Approach, first=66701, *, archive=None):
    torch.set_num_threads(1)
    path = "long65401/batch2048/step3569664.pt"
    net, _ = load(path)
    root = OUT / f"test{archive or first}"
    root.mkdir(exist_ok=False)
    boards = ("valley", "forward", "open")

    def play(seed, board, seat, opponent):
        actor = observer(Independent(net, True, seed * 100 + boards.index(board) * 10))
        result = match(actor, opponent, seed, seat, 16384, board)
        return dict(result, board=board, checkpoint=path, snapshots=actor.snapshots,
                    hq_turns=actor.turns)

    jobs = product(range(first, first+16), boards, (1, 2), ("B", "K"))
    for game in ordered(play, jobs, first):
        dest = root / "{board}-{seed}-{opponent}-{seat}.json".format(**game)
        with dest.open("x") as out:
            json.dump(game, out, allow_nan=False)
        print(dest.name, game["result"], game["reason"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
