"""One paired update on CCNU. No checkpoint writes or inference overrides."""
import os
import pickle
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from . import speed_trial as s
from .terminal_aux import terminal_loss, verified_wins


def norm(xs):
    return torch.stack([x.norm() for x in xs if x is not None]).norm()


@torch.no_grad()
def inspect(net, states, groups):
    logs, values, scores = [], [], []
    for i in range(0, len(states), 32):
        d, v = net(states[i:i+32])
        logs.append(d.logits.double().log_softmax(-1))
        values.append(v)
    for rows in groups:
        parts = []
        for i in range(0, len(rows), 32):
            r = rows[i:i+32]
            d, _ = net([x["state"] for x in r])
            parts.append(-d.log_prob(torch.tensor([x["index"] for x in r], device="cuda")))
        scores.append(torch.cat(parts))
    return logs, torch.cat(values), scores


def compare(a, b):
    kl = torch.cat([(x.exp()*(x-y).masked_fill(x.isneginf(), 0)).sum(-1)
                    for x, y in zip(a[0], b[0])])
    dv = (a[1]-b[1]).abs()
    print("KL mean/max", kl.mean().item(), kl.max().item(), "value MAE/max",
          dv.mean().item(), dv.max().item())
    for x, y in zip(a[2], b[2]):
        print(len(x), "NLL before/after, improved", x.mean().item(), y.mean().item(),
              (x > y).sum().item())


def run(probe=None, seed_offset=1500901, optimizer=None):
    assert torch.cuda.is_available()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    s.init()
    wins = verified_wins()
    other = []
    for p in sorted((s.train.OUT/"labels110701").glob("*.pt")):
        row = torch.load(p, weights_only=True, map_location="cpu")
        if "1" not in row:
            other.append(row["0"])
    if probe is not None:
        wins = probe.split(wins, other)
    batch, digest = s.unpack([s.sample(0, 0, pickle.dumps(s.policy.state_dict()), seed_offset=seed_offset)])
    print("batch", digest)
    path = s.ROOT+"step3323904.pt"
    ratios = []

    def auxiliary(net):
        params = tuple(net.parameters())
        g = torch.autograd.grad(terminal_loss(net, wins), params, allow_unused=True)
        base = norm(p.grad for p in params)
        scale = .01*base.clamp(max=.5)/norm(g).clamp_min(1e-12)
        ratios.append(scale*norm(g)/base.clamp_min(1e-12))
        for p, dx in zip(params, g):
            if dx is not None:
                p.grad.add_(dx*scale)

    for arm in ("control", "zero", "aux"):
        net, _ = s.load(path)
        net.train().cuda()
        opt = torch.optim.Adam(net.parameters(), lr=1e-5)
        opt.load_state_dict(torch.load(s.train.OUT/path, map_location="cpu", weights_only=True)["optimizer"])
        if arm == "control":
            before = inspect(net, batch[0], (wins, other))
        torch.manual_seed(2310901)
        kwargs = {} if arm == "control" else {"aux_backward": auxiliary if arm == "aux" else None}
        loss = (optimizer or s.train.optimize)(net, opt, batch, **kwargs)
        print(arm, loss)
        if probe is not None:
            probe.measure(arm, net)
        if arm == "control":
            ref = net.state_dict(), opt.state_dict(), loss
            after = inspect(net, batch[0], (wins, other))
            compare(before, after)
        elif arm == "zero":
            torch.testing.assert_close((net.state_dict(), opt.state_dict(), loss), ref, atol=0, rtol=0)
            print("ZERO_EXACT")
        else:
            r = torch.stack(ratios)
            assert r.isfinite().all() and r.max() <= .010001
            print("grad ratio n/mean/max", len(r), r.mean().item(), r.max().item())
            compare(after, inspect(net, batch[0], (wins, other)))
            print("COMPLETE")


if __name__ == "__main__":
    run()
