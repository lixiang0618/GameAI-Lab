"""Offline paired policy regression. Never execute the fitted head."""
import json
import torch
from . import KINDS, TERRAIN
from .pairs111801 import job, ordered
from .terminal_aux import train, ROOT, load
from .rank111401 import contacts


def design(state):
    b, _, edges = state
    cells = torch.cat([b.flatten(1), b.new_zeros(len(b), 1)], 1)[:, edges[:, 2]].T
    local = torch.cat([cells[:, :9], cells[:, :9]*cells[:, 10:11],
                       cells[:, :9]*cells[:, 21:22]], 1)
    kind = torch.nn.functional.one_hot(edges[:, 0], len(KINDS))
    return (kind[:, :, None]*local[:, None, :]).flatten(1).cuda().double()


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    line, = [l for l in (train.OUT/"pairs111801.log").read_text().splitlines() if l.startswith("games ")]
    seeds = json.loads(line.split(" ", 2)[2])
    pairs = list(ordered(job, [(i,) for i in seeds], seeds[0]))
    net, _ = load(ROOT+"step3323904.pt")
    net.cuda().eval()
    gram = torch.zeros((27*len(KINDS),)*2, device="cuda", dtype=torch.double)
    rhs = gram.new_zeros(len(gram))
    for _, pair, _, i in pairs:
        for j, state in enumerate(pair):
            x = design(state)
            y = x.new_zeros(len(x))
            if j == 0:
                logits = net([state])[0].logits[0]
                y[i] = logits.max()-logits[i]+1
            gram += x.T@x
            rhs += x.T@y
    w = torch.linalg.solve(gram+1e-6*torch.eye(len(gram), device="cuda"), rhs)
    assert w.isfinite().all()
    groups = {"winning": [], "other": [], "far": []}
    for _, _, sample, _ in contacts():
        groups["winning" if sample["win"] else "other"].append(sample)
    for path in sorted((train.OUT/"labels110701").glob("*.pt")):
        groups["far"].append(torch.load(path, weights_only=True, map_location="cpu")["0"])
    for name, rows in groups.items():
        changes = []
        for sample in rows:
            state, i = sample["state"], sample["index"]
            old = net([state])[0].logits[0]
            shift = design(state)@w
            new = old+shift
            changes.append([int(old.argmax()==i), int(new.argmax()==i), float(shift[i]),
                            int(old.argmax()!=new.argmax())])
        x = torch.tensor(changes)
        print(name, len(rows), "old/new/gain/changed", x[:,0].sum().item(),
              x[:,1].sum().item(), x[:,2].mean().item(), x[:,3].sum().item())
    print("COMPLETE")


if __name__ == "__main__":
    run()
