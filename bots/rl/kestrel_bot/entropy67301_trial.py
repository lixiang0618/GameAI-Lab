"""Compare default vs reduced late entropy on paired games and on identical pre-action states."""
from itertools import product
import json
import torch
from .duel import load
from .evaluate import match

from .eval_pool import ordered
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run(first=67301):
    if first not in (67301, 67501, 67801, 68001, 68201, 68401, 68601, 68801, 69101, 69301, 69501, 69701, 69901, 70101, 70401, 70501):
        raise ValueError(first)
    candidate, branch = {67301: ("entropy", "entropy67201"), 67501: ("lr", "lr67401"),
                         67801: ("lr", "lr67701"), 68001: ("clip", "clip67901"),
                         68201: ("clip", "clip68101"), 68401: ("adv", "adv68301"),
                         68601: ("shift", "shift68501"), 68801: ("shift", "shift68701"), 69101: ("weak", "anchor69001"), 69301: ("weak", "anchor69001"), 69501: ("weak", "anchor69401"), 69701: ("weighted", "weight69601"), 69901: ("weighted", "weight69801"), 70101: ("mixk", "mixk70001"), 70401: ("mixk", "mixk70301"), 70501: ("mixk", "mixk70001")}[first]
    torch.set_num_threads(1)
    paths = dict(control="long65401/batch2048/step3569664.pt",

                 anchor="extend64201/batch2048/step3364864.pt",
                 segment="segment64001/batch2048/step3364864.pt", old="control_v1/step3241984.pt")
    paths[candidate] = branch + "/batch2048/step3569664.pt"
    if first in (67801, 68201, 69501, 69901, 70401):
        paths["control"] = "base65801/batch2048/step3569664.pt"
    nets = {name: load(p)[0] for name, p in paths.items()}
    ref, _ = load(paths["control"].replace("3569664", "3364864"))
    assert all(torch.equal(t, ref.state_dict()[k]) for k, t in nets["anchor"].state_dict().items())
    root = OUT / f"test{first}"
    root.mkdir(exist_ok=False)
    boards = ("valley", "forward", "open")

    class Probe(HQTrace):
        @torch.no_grad()
        def act(self, game):
            before = len(self.turns)
            index = self.policy.steps
            decision = super().act(game)
            attacked = len(self.turns) > before
            if attacked or index % 128 == 0:
                states = [decision[0]]
                anchor = nets["anchor"](states)[0]
                policies = [nets[k](states)[0] for k in ("control", candidate)]
                values = [torch.distributions.kl_divergence(anchor, p).item() for p in policies]
                self.entropies.append([index, attacked, len(states[0][2]),
                                       *(p.entropy().item() for p in policies)])
                self.samples.append([index, attacked, *values])
            return decision

    def play(seed, board, seat, opponent, model):
        base = seed*100 + boards.index(board)*10
        actor = Probe(Independent(nets[model], True, base))
        actor.samples = []
        actor.entropies = []
        g = match(actor, opponent, seed, seat, 16384, board)
        g["opponent"] = opponent
        return dict(g, board=board, model=model, paths=paths, base=base,
                    hq_turns=actor.turns, kl=actor.samples, entropies=actor.entropies)

    seed_start = {67801: 67501, 68201: 68001, 68801: 68601, 69501: 69101, 69901: 69701, 70401: 70101}.get(first, first)
    jobs = product(range(seed_start, seed_start+8), boards, (1, 2), ("B", "K", "MasterBot", "AdvancedBot"), ("control", candidate))
    for g in ordered(play, jobs, first):
        path = root / "{board}-{seed}-{opponent}-{seat}-{model}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out, allow_nan=False)
        print(path.name, g["result"], g["reason"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, choices=(67301, 67501, 67801, 68001, 68201, 68401, 68601, 68801, 69101, 69301, 69501, 69701, 69901, 70101, 70401, 70501), default=67301)
    run(parser.parse_args().first)
