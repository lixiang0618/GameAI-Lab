"""Paired frozen mirror matches on identical seed lists, always score seat one."""
import json
import torch
from . import lead114301 as lead


def mirror(seed, step):
    lead.policy = lead.reference = models[step]
    return dict(lead.game(seed, 1), step=step)


if __name__ == "__main__":
    torch.set_num_threads(1)
    models = {s: lead.load(lead.ROOT+f"step{s}.pt")[0] for s in (3323904, 3241984)}
    jobs = [(seed, step) for seed in range(114801, 114865) for step in models]
    for row in lead.ordered(mirror, jobs, 114801):
        print(json.dumps(row), flush=True)
    print("COMPLETE")
