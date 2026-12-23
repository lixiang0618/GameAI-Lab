"""Paired late sampling temperature probe. Frozen weights, development seeds only."""
from itertools import product
import json
import torch
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .independent_trial import Independent
from .train import OUT


class LateSampler(Independent):
    def choose(self, dist):
        if self.steps > 2048 and self.temperature != 1:
            dist = torch.distributions.Categorical(logits=dist.logits / self.temperature)
        return super().choose(dist)


def run(first=70801):
    temperature = {70801: 1.15, 70901: 0.85, 71001: 0.85}[first]
    torch.set_num_threads(1)
    path = "mixk70001/batch2048/step3569664.pt"
    net, _ = load(path)
    root = OUT / f"test{first}"
    root.mkdir(exist_ok=False)

    def play(seed, seat, opponent, temperature):
        actor = LateSampler(net, True, seed * 100)
        actor.temperature = temperature
        g = match(actor, opponent, seed, seat, 16384, "valley")
        return dict(g, opponent=opponent, temperature=temperature, path=path,
                    board="valley", digest=actor.digest.hexdigest())

    jobs = product(range(first, first+8), (1, 2), ("B", "K", "MasterBot", "AdvancedBot"), (1., temperature))
    for g in ordered(play, jobs, first):
        p = root / "{seed}-{seat}-{opponent}-{temperature}.json".format(**g)
        with p.open("x") as out:
            json.dump(g, out, allow_nan=False)
        print(p.name, g["result"], g["decisions"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 70801)
