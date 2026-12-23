"""Single decision at 2048. No changes to weights, actions or rewards."""
from itertools import product
import json
import torch
from .late70801_trial import LateSampler
from .duel import duel, load
from .independent_trial import Independent
from .eval_pool import ordered
from .train import OUT, position_stats


class Conditional(LateSampler):
    snapshot = None
    temperature = 1.

    def act(self, game):
        if self.steps == 2048:
            self.snapshot = position_stats(game, game.current_player)
            own, enemy = self.snapshot["units"]
            self.snapshot["prefix"] = self.digest.hexdigest()
            if self.arm == "cool" or (self.arm == "conditional" and own >= 2*max(enemy, 1)):
                self.temperature = 0.85
        return super().act(game)


def run(first=71701):
    assert first in (71701,71801)
    torch.set_num_threads(1)
    path = "mixk70001/batch2048/step3569664.pt"
    old = "control_v1/step3241984.pt"
    net, ref = load(path)[0], load(old)[0]
    root = OUT / f"test{first}"
    root.mkdir(exist_ok=False)

    def play(seed, board, seat, arm):
        actor = Conditional(net, True, seed*100)
        actor.arm = arm
        other = Independent(ref, True, seed*100+1)
        g = duel(actor, other, seed, seat, 16384, board)
        return dict(g, arm=arm, board=board, path=path, old=old, snapshot=actor.snapshot,
                    temperature=actor.temperature, digest=actor.digest.hexdigest())

    jobs = product(range(first,first+16), ("valley","open"), (1,2), ("base","cool","conditional"))
    for g in ordered(play,jobs,first):
        p = root / "{seed}-{board}-{seat}-{arm}.json".format(**g)
        with p.open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(p.name,g["result"],g["temperature"],flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 71701)
