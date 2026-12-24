"""Frozen development ablation of late nucleus sampling, with no action-type rules."""
from itertools import product
import hashlib
import sys
import json
import torch
from . import encode, play
from .mixk73601 import PATH, PIN, NAMES
from .mixk73901 import Switch
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .train import OUT


def truncate(probs, threshold=.9):
    ranked, indices = probs.sort(descending=True, stable=True)
    keep = (ranked.cumsum(-1) - ranked) < threshold
    return torch.zeros_like(probs).scatter(-1, indices, ranked * keep)


class Nucleus:
    def __init__(self, net, threshold=.9):
        self.threshold = threshold
        self.net = net

    @torch.no_grad()
    def act(self, game):
        state, edges = encode(game)
        dist, value = self.net([state])
        sampler = torch.distributions.Categorical(probs=truncate(dist.probs, self.threshold))
        action = sampler.sample()
        play(game, edges[action.item()])
        return state, action.item(), sampler.log_prob(action).item(), value.item()


def run(target=74401):
    first = {74401: 73801, 74501: 74201, 75501: 73801, 75601: 74201}[target]
    threshold = .8 if target in (75501,75601) else .9
    torch.set_num_threads(1)
    test = torch.tensor([[.08,.8,.12],[.01,.01,.98]])
    torch.testing.assert_close(truncate(test), torch.tensor([[0.,.8,.12],[0.,0.,.98]]))
    torch.testing.assert_close(truncate(torch.tensor([[.06,.85,.09]]), .8), torch.tensor([[0.,.85,0.]]))
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    assert net.count_power == 0
    root = OUT/f"test{target}"
    root.mkdir(exist_ok=False)

    def job(name, seed, seat):
        file = f"{seed}-{name}-{seat}.json"
        base = json.loads((OUT/f"test{first}"/file).read_text())
        row = match(Switch(net, Nucleus(net, threshold)), name, seed, seat, 16384, "valley")
        for key in ("potential_samples", "checkpoints"):
            prefix = lambda g: [x for x in g[key] if x["step"] <= 2048]
            assert json.loads(json.dumps(prefix(row))) == prefix(base)
        if base["decisions"] <= 2048:
            assert all(row[k]==base[k] for k in ("decisions","result","position","taken"))
        return file, dict(row, switch=2048, top_p=threshold)

    jobs = product(NAMES, range(first,first+16), (1,2))
    for file, row in ordered(job, jobs, target):
        with (root/file).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(file, row["result"], row["decisions"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 74401)
