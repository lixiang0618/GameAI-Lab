"""Frozen policies, matched knight HQ Seize margins against best same-unit alternatives."""
from collections import defaultdict
import torch
from . import KINDS
from .rank111401 import contacts
from .terminal_aux import ROOT, load


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    rows = list(contacts())
    assert len(rows) == len({r[0] for r in rows}) == 37
    assert sum(r[2]["win"] for r in rows) == 14
    for step in (1815552, 3241984, 3323904):
        net, actual = load(ROOT+f"step{step}.pt")
        assert actual == step
        net.cuda().double().eval()
        stats = defaultdict(list)
        for seed, unit, sample, cell in rows:
            assert unit == "K"
            b, info, edges = sample["state"]
            states = [(b.double(), info.double(), edges)]
            for hp in (12, 13, 14, 15):
                board = b.double()
                board.flatten(1)[21, cell] = hp/20
                board.flatten(1)[22, cell] = hp/18
                states.append((board, info.double(), edges))
            logits = net(states)[0].logits
            i = sample["index"]
            same = edges[:, 2] == cell
            same[i] = False
            for kind in ("all", "move", "attack"):
                mask = same if kind == "all" else same & (edges[:, 0] == KINDS.index(kind))
                if not mask.any():
                    continue
                gap = logits[:, i]-logits[:, mask.cuda()].amax(1)
                stats[kind].append((sample["win"], gap.cpu()))
        for name, records in stats.items():
            natural = torch.stack([g[0] for win, g in records if win])
            gaps = torch.stack([g[1:] for _, g in records])
            diff = gaps.diff()
            print(step, name, len(records), "natural winning above/total", int((natural > 0).sum()),
                  len(natural), "mean", natural.mean().item(), "HP14 above", int((gaps[:, 2] > 0).sum()),
                  "increments", diff.mean(0).tolist(), "negative", (diff < 0).sum(0).tolist())
    print("COMPLETE")


if __name__ == "__main__":
    run()
