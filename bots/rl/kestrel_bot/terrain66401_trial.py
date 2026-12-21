"""Compare constant vs varied terrain on paired games and on identical pre-action states."""
from itertools import product
import json
import torch
from .duel import duel, load

from .eval_pool import ordered
from .hq_trace import HQTrace
from .independent_trial import Independent
from .train import OUT


def run(control, terrain, archive):
    torch.set_num_threads(1)
    paths = dict(control=f"{control}/batch2048/step3569664.pt",
                 terrain=f"{terrain}/batch2048/step3569664.pt",
                 anchor="extend64201/batch2048/step3364864.pt",
                 segment="segment64001/batch2048/step3364864.pt", old="control_v1/step3241984.pt")
    nets = {name: load(p)[0] for name, p in paths.items()}
    ref, _ = load(f"{control}/batch2048/step3364864.pt")
    assert all(torch.equal(t, ref.state_dict()[k]) for k, t in nets["anchor"].state_dict().items())
    root = OUT / "test66401" / archive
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
                values = [torch.distributions.kl_divergence(anchor, nets[k](states)[0]).item()
                          for k in ("control", "terrain")]
                self.samples.append([index, attacked, *values])
            return decision

    def play(seed, board, seat, opponent, model):
        base = seed*100 + boards.index(board)*10
        actor = Probe(Independent(nets[model], True, base))
        actor.samples = []
        other = Independent(nets[opponent], True, base+1)
        g = duel(actor, other, seed, seat, 16384, board)
        g["opponent"] = opponent
        return dict(g, board=board, model=model, paths=paths, base=base,
                    hq_turns=actor.turns, kl=actor.samples)

    jobs = product(range(66401, 66409), boards, (1, 2), ("old", "segment"), ("control", "terrain"))
    for g in ordered(play, jobs, 66401):
        path = root / "{board}-{seed}-{opponent}-{seat}-{model}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out, allow_nan=False)
        print(path.name, g["result"], g["reason"], flush=True)
    print("ARM_COMPLETE", archive)


if __name__ == "__main__":
    (OUT / "test66401").mkdir(exist_ok=False)
    run("long65401", "terrain66101", "original")
    run("base65801", "terrain66201", "repeat")
    print("TEST_COMPLETE")
