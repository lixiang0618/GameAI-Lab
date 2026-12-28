"""Offline paired and wide residual comparisons. No policy execution."""
import pickle
from copy import deepcopy
from random import Random
import torch
from .paired112602 import design
from .pairs111801 import s, reseed, ordered, label, encode
from .terminal_aux import ROOT, load, train
from .rank111401 import contacts


def collect(seed):
    reseed(seed)
    g, enemy = s.train.setup(seed, 1, "K")
    bots = {1: s.train.strategy(g, 1, Random(seed+2), "K"), 2: enemy}
    while not g.game_over and g.turn_number <= 40:
        r = label(g)
        if r:
            xy = encode(g)[1][r["index"]].src
            hp = g.get_unit_at_position(*xy).health
            rows = []
            for d in dict.fromkeys([hp, hp+1, 1, 5, 10, 15, 20, 30, 40, 50]):
                c = deepcopy(g)
                c.grid.get_tile(*xy).health = d
                a = label(c)
                assert a["index"] == r["index"]
                rows.append(a)
            return pickle.dumps(rows)
        bots[g.current_player].take_turn()
    return []


def fit(x, y):
    active = x.abs().sum(0) > 0
    x = x[:, active]
    w = torch.linalg.solve(x.T@x+1e-6*torch.eye(x.size(1), device=x.device), x.T@y)
    # Fit a smooth bounded residual for each observed feature block.
    # Zero inputs receive only the shared sigmoid floor.
    v = torch.zeros_like(w, requires_grad=True)
    opt = torch.optim.LBFGS([v], max_iter=200, line_search_fn="strong_wolfe")
    cap = y.max()
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x@v-20, (y>0).double(),
                    reduction="sum")+1e-6*v.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    assert torch.isfinite(v).all()
    return active, w, v.detach(), cap


def run():
    torch.set_num_threads(1)
    first = 2460001
    groups = [pickle.loads(g) for g in ordered(collect, [(i,) for i in range(first, first+256)], first) if g]
    print("groups", len(groups))
    net, _ = load(ROOT+"step3323904.pt")
    net.cuda().eval().requires_grad_(False)
    data = []
    for group in groups:
        for j, r in enumerate(group):
            x = design(r["state"])
            y = x.new_zeros(len(x))
            if r["win"]:
                z = net([r["state"]])[0].logits[0]
                y[r["index"]] = z.max()-z[r["index"]]+1
            data.append((j, x, y))
    heads = {}
    for name, limit in (("pair", 2), ("wide", 11)):
        x, y = [torch.cat([row[k] for row in data if row[0]<limit]) for k in (1, 2)]
        heads[name] = fit(x, y)
        print(name, len(y), int((y>0).sum()), float(heads[name][-1]))
    with (train.OUT/"bounded112702.pt").open("xb") as f:
        torch.save(heads, f)
    tests = {"win": [], "near": [], "far": []}
    for path in sorted((train.OUT/"labels110701").glob("*.pt")):
        rows = torch.load(path, map_location="cpu", weights_only=True)
        tests["far"].append(rows["0"])
        if "1" in rows:
            tests["win"].append(rows["1"])
    tests["near"] = [r for _, _, r, _ in contacts() if not r["win"]]
    for group, rows in tests.items():
        stats = {}
        for r in rows:
            x = design(r["state"])
            old = net([r["state"]])[0].logits[0].double().log_softmax(0)
            i = r["index"]
            for name, (active, w, v, cap) in heads.items():
                a = x[:, active]
                for mode, shift in (("linear", a@w), ("bounded", cap*(a@v-20).sigmoid())):
                    new = (old+shift).log_softmax(0)
                    kl = (old.exp()*(old-new)).sum()
                    stats.setdefault((name, mode), []).append([float(shift[i].abs()), float(kl),
                        int(new.argmax()==i), int(old.argmax()!=new.argmax())])
        for key, values in stats.items():
            t = torch.tensor(values, dtype=torch.double)
            assert t.isfinite().all()
            print(group, len(rows), key, "abs shift/KL mean,max", t[:, :2].mean(0).tolist(),
                  t[:, :2].amax(0).tolist(), "hits/changes", t[:, 2:].sum(0).tolist())
    print("COMPLETE")


if __name__ == "__main__":
    run()
