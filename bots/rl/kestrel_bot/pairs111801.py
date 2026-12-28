"""Engine-checked synthetic HQ pairs. Readouts never enter policy selection."""
from copy import deepcopy
from random import Random
import torch
from . import encode
from .contact111301 import reseed, s, ordered, label
from .terminal_aux import ROOT, load


def job(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: enemy}
    while not g.game_over and g.turn_number <= 40:
        r = label(g)
        if r:
            i = r["index"]
            xy = encode(g)[1][i].src
            hp = g.get_unit_at_position(*xy).health
            pair = []
            for offset in (0, 1):
                clone = deepcopy(g)
                clone.grid.get_tile(*xy).health = hp+offset
                a = label(clone)
                assert a["index"] == i and a["win"] == (offset == 0)
                pair.append(a["state"])
            b, info, e = pair[0]
            cell = int(e[i, 2])
            assert torch.equal(info, pair[1][1]) and torch.equal(e, pair[1][2])
            assert (b != pair[1][0]).sum() == 1
            assert round(50*b.flatten(1)[10, cell].item()) == hp
            return seed, pair, cell, i
        bots[g.current_player].take_turn()
    return None


def evaluate(name, features):
    n = len(features)//2
    x = features.double()
    y = x.new_tensor([1., -1.]).repeat(n)
    pred = torch.empty_like(y)
    for fold in range(5):
        test = (torch.arange(n, device=x.device)%5 == fold).repeat_interleave(2)
        z = x-x[~test].mean(0)
        z /= z[~test].std(0).clamp_min(1e-6)
        a = z[~test]
        w = torch.linalg.solve(a.T@a + 1e-6*torch.eye(a.size(1), device=x.device), a.T@y[~test])
        pred[test] = z[test]@w
    assert pred.isfinite().all()
    correct = (pred*y > 0).view(n, 2)
    print(name, "correct", int(correct.sum()), "both", int(correct.all(1).sum()),
          "ordered", int((pred[::2] > pred[1::2]).sum()))


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    start = 2411801
    rows = [r for r in ordered(job, [(i,) for i in range(start, start+512)], start) if r]
    assert len(rows) == len({r[0] for r in rows}) >= 10
    print("games", len(rows), [r[0] for r in rows])
    net, _ = load(ROOT+"step3323904.pt")
    net.cuda().double().eval()
    cache = {}
    def capture(key):
        def hook(m, args, out):
            cache[key] = out
        return hook
    net.cnn.register_forward_hook(capture("cnn"))
    net.actor[1].register_forward_hook(capture("hidden"))
    parts = []
    for _, pair, cell, i in rows:
        net([(b.double(), info.double(), e) for b, info, e in pair])
        raw = torch.stack([b.flatten(1)[[10, 21], cell] for b, _, _ in pair]).cuda()
        parts.append((raw, cache["cnn"].flatten(2)[:, :, cell], cache["hidden"][:, i]))
    raw, cnn, hidden = [torch.cat(x) for x in zip(*parts)]
    print("hp", (raw[::2, 1]*20).round().unique(return_counts=True))
    for name, x in (("durability", raw[:, :1]), ("raw", raw), ("cnn", cnn), ("hidden", hidden)):
        evaluate(name, x)
    print("COMPLETE")


if __name__ == "__main__":
    run()
