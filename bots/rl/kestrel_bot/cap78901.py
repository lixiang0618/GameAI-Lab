"""Measure the learner-only cutoff against both D260 anchors without changing play."""
from itertools import product
import json
from .mixk74701 import torch, OUT, load, ordered, duel, position_stats


class Probe:
    def __init__(self, net, seat):
        self.net, self.seat = net, seat
        self.steps = 0
        self.frames = {}

    def act(self, game):
        if self.steps in (4096, 8192, 12288):
            self.frames[self.steps] = position_stats(game, self.seat)
        self.steps += 1
        return self.net.act(game)


def main():
    torch.set_num_threads(1)
    actors, refs = {}, {}
    for trial in (78301, 78601):
        actors[trial], step = load(f"credit{trial}/span512/step3569664.pt")
        assert step == 3569664
    for ref in ("extend64201", "tether64501"):
        refs[ref], step = load(f"{ref}/batch2048/step3487744.pt")
        assert step == 3487744
    root = OUT / "test78901"
    root.mkdir(exist_ok=False)

    def job(ref, seed, seat):
        games = {}
        for trial, net in actors.items():
            probe = Probe(net, seat)
            g = duel(probe, refs[ref], seed, seat, 16384, "valley")
            assert probe.steps == g["moves"][seat-1]
            games[trial] = dict(g, learner_frames=probe.frames)
        return f"{seed}-{ref}-{seat}.json", games

    for name, games in ordered(job, list(product(refs, range(78901,78933), (1,2))), 78901):
        with (root/name).open("x") as f:
            json.dump(games, f, allow_nan=False)
        print(name, *(g["result"] for g in games.values()), flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    main()
