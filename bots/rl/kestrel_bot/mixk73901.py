"""Paired development ablation of action-count correction after 2048 decisions."""
import hashlib
from itertools import product
import json
import torch
from .mixk73601 import PATH, PIN, NAMES
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .train import OUT


class Switch:
    def __init__(self, base, adjusted):
        self.base = base
        self.adjusted = adjusted
        self.steps = 0

    def act(self, game):
        policy = self.base if self.steps < 2048 else self.adjusted
        self.steps += 1
        return policy.act(game)


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    base, _ = load(PATH)
    adjusted, _ = load(PATH)
    assert base.count_power == 0
    adjusted.count_power = 0.25
    root = OUT/"test73901"
    root.mkdir(exist_ok=False)

    def play(name, seed, seat):
        file = f"{seed}-{name}-{seat}.json"
        original = json.loads((OUT/"test73801"/file).read_text())
        row = match(Switch(base, adjusted), name, seed, seat, 16384, "valley")
        for key in ("potential_samples", "checkpoints"):
            prefix = lambda game: [x for x in game[key] if x["step"] <= 2048]
            assert json.loads(json.dumps(prefix(row))) == prefix(original)
        if original["decisions"] <= 2048:
            for key in ("decisions","result","position","taken"):
                assert row[key] == original[key]
        return file, dict(row, switch=2048, power=adjusted.count_power)

    jobs = product(NAMES, range(73801,73817), (1,2))
    for file, row in ordered(play, jobs, 73901):
        with (root/file).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(file, row["result"], row["decisions"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
