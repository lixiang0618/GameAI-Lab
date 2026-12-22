"""Compare default vs reduced late entropy or learning rate on paired games and on identical pre-action states."""
from itertools import product
import json
import torch
from .duel import duel, load

from .eval_pool import ordered
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run(first=67201):
    if first not in (67201, 67401, 67601, 67701, 67901, 68101, 68301, 68501, 68701, 68901, 69001, 69201, 69401, 69601, 69801, 70001, 70201, 70301, 70601, 70701):
        raise ValueError(first)
    candidate = {67201: "entropy", 67901: "clip", 68101: "clip", 68301: "adv", 68501: "shift", 68701: "shift", 68901: "shift", 69001: "weak", 69201: "weak", 69401: "weak", 69601: "weighted", 69801: "weighted", 70001: "mixk", 70201: "mixk", 70301: "mixk", 70601: "mixk", 70701: "mixk"}.get(first, "lr")
    torch.set_num_threads(1)
    paths = dict(control="long65401/batch2048/step3569664.pt",

                 anchor="extend64201/batch2048/step3364864.pt",
                 segment="segment64001/batch2048/step3364864.pt", old="control_v1/step3241984.pt")
    paths[candidate] = {"mixk": "mixk70001", "weighted": "weight69601", "weak": "anchor69001", "shift": "shift68501" if first == 68501 else "shift68701", "adv": "adv68301", "clip": "clip67901", "lr": "lr67401", "entropy": "entropy67201"}[candidate] + "/batch2048/step3569664.pt"
    if first == 67701:
        paths.update(control="base65801/batch2048/step3569664.pt", lr="lr67701/batch2048/step3569664.pt")
    if first == 70301:
        paths.update(control="base65801/batch2048/step3569664.pt", mixk="mixk70301/batch2048/step3569664.pt")
    if first == 69801:
        paths.update(control="base65801/batch2048/step3569664.pt", weighted="weight69801/batch2048/step3569664.pt")
    if first == 69401:
        paths.update(control="base65801/batch2048/step3569664.pt", weak="anchor69401/batch2048/step3569664.pt")
    if first == 68101:
        paths.update(control="base65801/batch2048/step3569664.pt", clip="clip68101/batch2048/step3569664.pt")
    opponents = ("old", "segment")
    if first == 70601:
        paths.pop("segment")
        paths["champion"] = "slow/step1815552.pt"
        opponents = ("old", "champion")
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
        other = Independent(nets[opponent], True, base+1)
        g = duel(actor, other, seed, seat, 16384, board)
        g["opponent"] = opponent
        return dict(g, board=board, model=model, paths=paths, base=base,
                    hq_turns=actor.turns, kl=actor.samples, entropies=actor.entropies)

    seed_start = {67701: 67601, 68101: 67901, 68701: 68501, 69401: 69001, 69801: 69601, 70301: 70001}.get(first, first)
    jobs = product(range(seed_start, seed_start+(20 if first == 70601 else 16 if seed_start == 67601 else 8)), boards, (1, 2), opponents, ("control", candidate))
    if first == 70701:
        jobs = product(range(70701, 70741), ("forward",), (1, 2), ("old",), ("control", candidate))
    for g in ordered(play, jobs, first):
        path = root / "{board}-{seed}-{opponent}-{seat}-{model}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out, allow_nan=False)
        print(path.name, g["result"], g["reason"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, choices=(67201, 67401, 67601, 67701, 67901, 68101, 68301, 68501, 68701, 68901, 69001, 69201, 69401, 69601, 69801, 70001, 70201, 70301, 70601, 70701), default=67201)
    run(parser.parse_args().first)
