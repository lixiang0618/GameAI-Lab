"""Within-unit ranking and HP sensitivity on D407 natural HQ contacts."""
from collections import Counter
import json
import torch
from . import TYPES
from .contact111301 import job
from .terminal_aux import train, load, ROOT


def contacts():
    lines = (train.OUT/"contact111301.log").read_text().splitlines()
    assert "COMPLETE" in lines
    for line in lines:
        if not line.startswith("[2"):
            continue
        seed, rows, reason = json.loads(line)
        if not any(r[3] == 14 for r in rows):
            continue
        _, samples, end = job(seed)
        assert reason == end and len(samples) == len(rows)
        for sample, row in zip(samples, rows):
            if row[3] != 14:
                continue
            board, _, edges = sample["state"]
            cell = edges[sample["index"], 2]
            v = board.flatten(1)[:, cell]
            hp = round(20*v[21].item())
            assert row == [sample["turn"], sample["player"], hp,
                           round(50*v[10].item()), int(sample["win"])]
            yield seed, TYPES[int(v[12:20].argmax())], sample, cell


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    rows = list(contacts())
    assert len(rows) == len({r[0] for r in rows}) == 37
    net, step = load(ROOT+"step3323904.pt")
    assert step == 3323904
    net.cuda().double().eval()
    raw = []
    net.actor.register_forward_hook(lambda m, args, out: raw.append(out.squeeze(-1)))
    data = []
    parts = []
    for seed, unit, sample, cell in rows:
        b, info, edges = sample["state"]
        v = b.flatten(1)[:, cell]
        maximum = round(20*v[21].item()/v[22].item())
        states = [(b.double(), info.double(), edges)]
        if maximum >= 15:
            for hp in (12, 13, 14, 15):
                board = b.double()
                board.flatten(1)[21, cell] = hp/20
                board.flatten(1)[22, cell] = hp/maximum
                states.append((board, info.double(), edges))
        d, _ = net(states)
        i = sample["index"]
        logp = d.logits[:, i]
        if len(states) == 5:
            change = raw[-1][3]-raw[-1][2]
            same = (edges[:, 2] == cell).cuda()
            same[i] = False
            valid = (edges[:, 2] != cell).cuda()
            if same.any() and valid.any():
                parts.append(torch.stack([change[i], change[same].mean(), change[valid].mean(),
                                          change[i]-(logp[3]-logp[2])]).cpu())
        data.append((unit, sample["win"], raw.pop()[0, i].item(), logp[0].item(),
                     int(d.logits[0].argmax() == i), logp[1:].diff().cpu()))
        print(seed, unit, sample["win"], data[-1][2:5])
    print(Counter(r[:2] for r in data))
    for unit in sorted({r[0] for r in data}):
        group = [r for r in data if r[0] == unit]
        print(unit, "top1 wins", sum(r[4] for r in group if r[1]))
        for k in (2, 3):
            diff = [a[k]-b[k] for a in group if a[1] for b in group if not b[1]]
            if diff:
                print("score", k, "correct pairs", sum(x > 0 for x in diff), len(diff))
        changes = [r[5] for r in group if r[5].numel()]
        if changes:
            x = torch.stack(changes)
            print("HP increments", x.mean(0).tolist(), "positive", (x > 0).sum(0).tolist(),
                  "cross exceeds both", int((x[:, 1] > x[:, [0, 2]].amax(1)).sum()))
    if parts:
        a = torch.stack(parts)
        print("seize/same source/other/logZ", len(a), a.mean(0).tolist(), (a > 0).sum(0).tolist())
    print("COMPLETE")


if __name__ == "__main__":
    run()
