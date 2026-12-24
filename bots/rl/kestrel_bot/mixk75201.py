"""Branch before the first HQ entry on one frozen development trajectory."""
from itertools import product
import hashlib
import json
import torch
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .mixk73601 import PATH, PIN
from .mixk74701 import Ahead
from .threat_trial import invaded
from .train import OUT, position_stats


class Branch(Ahead):
    def __init__(self, net, step, seed, restore):
        super().__init__(net, switch=1024)
        self.step, self.seed, self.restore = step, seed, restore
        self.entry = self.invasion = None

    def act(self, game):
        if self.steps == self.step:
            self.entry = position_stats(game, game.current_player)
            torch.random.default_generator.manual_seed(self.seed)
        if self.invasion is None and invaded(game, game.current_player):
            self.invasion = self.steps
        if self.restore and self.steps >= self.step:
            self.steps += 1
            return self.net.act(game)
        return super().act(game)


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    old = json.loads((OUT/"test74801/73811-K-1.json").read_text())
    root = OUT/"test75201"
    root.mkdir(exist_ok=False)

    def pair(seed, step):
        rows = []
        for restore in (False, True):
            actor = Branch(net, step, seed, restore)
            g = match(actor, "K", 73811, 1, 8192, "valley")
            assert actor.entry and (actor.invasion is None or actor.invasion >= step)
            prefix = lambda r: [p for p in r["potential_samples"] if p["step"]<=step]
            assert json.loads(json.dumps(prefix(g))) == prefix(old)
            rows.append(dict(g, branch=step, sample_seed=seed, entry=actor.entry,
                             invasion=actor.invasion, restore=restore))
        assert rows[0]["entry"] == rows[1]["entry"]
        return seed, step, rows

    jobs = product(range(75201,75217), (1024,1152,1216))
    for seed, step, rows in ordered(pair, jobs, 75201):
        with (root/f"{seed}-{step}.json").open("x") as f:
            json.dump(rows, f, allow_nan=False)
        print(seed, step, *[g["result"] for g in rows], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
