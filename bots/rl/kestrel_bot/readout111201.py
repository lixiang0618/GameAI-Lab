"""Grouped out-of-fold linear readouts on natural HQ observations only."""
import torch
from .terminal_aux import verified_wins, train, load, ROOT


def probe(x, y, folds):
    pred = torch.empty_like(y)
    for fold in range(5):
        test = folds == fold
        a = x[~test]
        z = (x-a.mean(0))/a.std(0).clamp_min(1e-6)
        a, b = z[~test], y[~test]
        w = torch.linalg.solve(a.T@a + torch.eye(a.size(1), device=x.device),
                               a.T@(b-b.mean()))
        pred[test] = z[test]@w+b.mean()
    return pred


def report(name, score, y):
    assert score.isfinite().all()
    pos = y.bool()
    diff = score[pos, None]-score[~pos]
    rank = score[None, :] >= score[pos, None]
    ap = ((rank.double()@y)/rank.sum(1)).mean()
    print(name, "AUC", ((diff > 0).double()+.5*(diff == 0)).mean().item(),
          "AP", ap.item(), "hits25", int(y[score.topk(25).indices].sum()))


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    assert len(verified_wins()) == 25
    net, _ = load(ROOT+"step3323904.pt")
    net.cuda().eval().requires_grad_(False)
    rows, groups, counts = [], [], [0, 0]
    for path in sorted((train.OUT/"labels110701").glob("*.pt")):
        data = torch.load(path, weights_only=True, map_location="cpu")
        k = int("1" in data)
        groups.extend([counts[k] % 5]*len(data))
        counts[k] += 1
        rows.extend(data.values())
    assert counts == [592, 25]
    folds = torch.tensor(groups, device="cuda")
    y = torch.tensor([r["win"] for r in rows], device="cuda", dtype=torch.double)
    cache = {}
    def save(key):
        def hook(module, args, out):
            cache[key] = out
        return hook
    net.cnn.register_forward_hook(save("cnn"))
    net.actor[1].register_forward_hook(save("hidden"))
    net.actor.register_forward_hook(save("score"))
    parts = []
    for start in range(0, len(rows), 32):
        batch = rows[start:start+32]
        states = [r["state"] for r in batch]
        dist, _ = net(states)
        idx = torch.arange(len(batch), device="cuda")
        slot = torch.tensor([r["index"] for r in batch], device="cuda")
        cell = torch.stack([s[2][r["index"], 2] for s, r in zip(states, batch)]).cuda()
        raw = torch.stack([s[0] for s in states]).cuda().flatten(2)[idx, :, cell]
        parts.append((raw[:, [10, 21]], cache["cnn"].flatten(2)[idx, :, cell],
                      cache["hidden"][idx, slot], cache["score"][idx, slot],
                      dist.logits[idx, slot, None]))
    raw, cnn, hidden, score, logp = [torch.cat(x).double() for x in zip(*parts)]
    assert torch.equal((raw[:, 1]*20).round() >= (raw[:, 0]*50).round(), y.bool())
    for mask in (y.bool(), ~y.bool()):
        print('durability range', (50*raw[mask, 0]).aminmax())
    report('direct', -raw[:, 0], y)
    for name, x in (("durability", raw[:, :1]), ("raw", raw), ("cnn", cnn), ("hidden", hidden)):
        report(name, probe(x, y, folds), y)
    report("actor", score.flatten(), y)
    report("logp", logp.flatten(), y)
    print("COMPLETE")


if __name__ == "__main__":
    run()
