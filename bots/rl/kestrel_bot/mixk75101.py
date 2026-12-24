"""Conditional continuations at first invasion, no forced defense actions."""
import json
import torch
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .mixk73601 import PATH
from .mixk74701 import Ahead
from .threat_trial import invaded
from .train import OUT, position_stats


class Continuation(Ahead):
    def __init__(self, net, seed, restore):
        super().__init__(net, switch=1024)
        self.seed = seed
        self.restore = restore
        self.entry = None

    def act(self, game):
        if self.active and invaded(game, game.current_player):
            if self.entry is None:
                self.entry = dict(step=self.steps, **position_stats(game, game.current_player))
                torch.random.default_generator.manual_seed(self.seed)
            if self.restore:
                self.steps += 1
                return self.net.act(game)
        return super().act(game)


def run():
    torch.set_num_threads(1)
    net, _ = load(PATH)
    root = OUT/"test75101"
    root.mkdir(exist_ok=False)

    def pair(seed):
        rows = []
        for restore in (False, True):
            actor = Continuation(net, seed, restore)
            row = match(actor, "K", 73811, 1, 8192, "valley")
            assert actor.entry and actor.entry["rounds"] == 56
            rows.append(dict(row, entry=actor.entry, restore=restore))
        assert rows[0]["entry"] == rows[1]["entry"]
        return seed, rows

    for seed, rows in ordered(pair, [(i,) for i in range(75101,75133)], 75101):
        with (root/f"{seed}.json").open("x") as f:
            json.dump(rows, f, allow_nan=False)
        print(seed, *[g["result"] for g in rows], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
