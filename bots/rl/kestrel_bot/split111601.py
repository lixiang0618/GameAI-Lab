"""Offline feature swaps only. No hybrid edge enters the game."""
import torch
from . import KINDS
from .rank111401 import contacts
from .terminal_aux import ROOT, load


def split(actor, move, seize):
    # Same unit, source and context. Average both substitution orders.
    kind = move.clone()
    kind[:, :12] = seize[:12]
    target = move.clone()
    target[:, 42:66] = seize[42:66]
    both = kind.clone()
    both[:, 42:66] = seize[42:66]
    assert torch.equal(both, seize.expand_as(move))
    x = torch.stack([move, kind, target, both])
    a, b, c, d = actor(x).squeeze(-1)
    interaction = d-b-c+a
    centered = x.clone()
    centered[..., 66:] = 0
    z = actor(centered).squeeze(-1)
    return torch.stack([d-a, b-a+interaction/2, c-a+interaction/2,
                        interaction, d-a-(z[3]-z[0])], 1)


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    rows = [r for r in contacts() if r[2]["win"]]
    assert len(rows) == 14
    for step in (1815552, 3241984, 3323904):
        net, actual = load(ROOT+f"step{step}.pt")
        assert actual == step and not net.count_power
        net.cuda().double().eval()
        self_target = []
        best, avg, destinations = [], [], []
        for seed, unit, sample, cell in rows:
            b, info, edges = sample["state"]
            cache = []
            hook = net.actor.register_forward_pre_hook(lambda m, args: cache.append(args[0][0]))
            logits = net([(b.double(), info.double(), edges)])[0].logits[0]
            hook.remove()
            i = sample["index"]
            destinations.append(int(edges[i, 3]))
            mask = ((edges[:, 2] == cell) & (edges[:, 0] == KINDS.index("move"))).cuda()
            out = split(net.actor, cache[0][mask], cache[0][i])
            torch.testing.assert_close(out[:, 0], logits[i]-logits[mask], atol=1e-10, rtol=0)
            torch.testing.assert_close(out[:, 0], out[:, 1]+out[:, 2], atol=1e-10, rtol=0)
            local = cache[0][i].clone()
            local[42:66] = local[18:42]
            gain = net.actor(local).squeeze()-net.actor(cache[0][i]).squeeze()
            self_target.append(torch.stack([gain, gain+logits[i]-logits[mask].max()]))
            best.append(out[logits[mask].argmax()])
            avg.append(out.mean(0))
        test = torch.stack(self_target)
        print("self gain/gap", test.mean(0).tolist(), "above", (test > 0).sum(0).tolist())
        print(step, "dst sentinel", destinations.count(225))
        for name, data in (("best", best), ("avg", avg)):
            x = torch.stack(data)
            print(name, "gap/kind/dst/interaction/context", x.mean(0).tolist(),
                  "negative", (x < 0).sum(0).tolist())


if __name__ == "__main__":
    run()
    print("COMPLETE")
