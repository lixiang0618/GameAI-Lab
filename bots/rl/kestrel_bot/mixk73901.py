"""Paired development ablation of action-count correction after 2048 decisions."""
import sys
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


def run(first=73801):
    assert first in (73801,74201)
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    base, _ = load(PATH)
    adjusted, _ = load(PATH)
    assert base.count_power == 0
    adjusted.count_power = 0.25
    root = OUT/f"test{first+100}"
    root.mkdir(exist_ok=False)

    def play(name, seed, seat):
        file = f"{seed}-{name}-{seat}.json"
        if first == 74201:
            original = match(base, name, seed, seat, 16384, "valley")
        else:
            original = json.loads((OUT/"test73801"/file).read_text())
        row = match(Switch(base, adjusted), name, seed, seat, 16384, "valley")
        for key in ("potential_samples", "checkpoints"):
            prefix = lambda game: [x for x in game[key] if x["step"] <= 2048]
            assert json.loads(json.dumps(prefix(row))) == json.loads(json.dumps(prefix(original)))
        if original["decisions"] <= 2048:
            for key in ("decisions","result","position","taken"):
                assert row[key] == original[key]
        return file, original, dict(row, switch=2048, power=adjusted.count_power)

    jobs = product(NAMES, range(first,first+16), (1,2))
    if first == 74201:
        (OUT/f"test{first}").mkdir(exist_ok=False)
    for file, original, row in ordered(play, jobs, first+100):
        if first == 74201:
            with (OUT/f"test{first}"/file).open("x") as f:
                json.dump(original, f, allow_nan=False)
        with (root/file).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(file, row["result"], row["decisions"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 73801)
