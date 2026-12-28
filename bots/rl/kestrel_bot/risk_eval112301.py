"""By-game held-out diagnostic only. Candidate labels never enter PPO."""
import json
from collections import Counter
import torch
from .train import OUT


def run():
    lines = (OUT/"risk112301.log").read_text().splitlines()
    assert "COMPLETE" in lines
    games = [json.loads(l) for l in lines if l.startswith("[2")]
    assert [s for s, _ in games] == list(range(2450001, 2450513))
    rows = [(s, r) for s, group in games for r in group]
    print("last soldier", Counter((r[-1], r[-2]) for s, r in rows if r[2] == 1))
    test = torch.tensor([s >= 2450257 for s, r in rows], device="cuda")
    for outcome in ("win", "loss"):
        y = torch.tensor([r[-1] == outcome for s, r in rows], device="cuda", dtype=torch.double)
        print(outcome, "fit/test", int(y[~test].sum()), int(y[test].sum()), len(rows), int(test.sum()))
        if not y[test].any() or not y[~test].any():
            continue
        for counts in (False, True):
            def features(r):
                x = []
                for t, owner, dur, hp, unit in r[4:6]:
                    x += [owner, dur, hp]+[int(unit == i) for i in range(8)]+[int(t == i) for i in range(9)]
                if counts:
                    x += [int(n == i) for n in r[2:4] for i in (1, 2)]
                return x
            x = y.new_tensor([features(r) for s, r in rows])
            z = (x-x[~test].mean(0))/x[~test].std(0).clamp_min(1e-6)
            a, b = z[~test], y[~test]
            w = torch.linalg.solve(a.T@a+torch.eye(a.size(1), device="cuda"), a.T@(b-b.mean()))
            score = z[test]@w
            truth = y[test]
            rank = score[None, :] >= score[truth.bool(), None]
            ap = ((rank.double()@truth)/rank.sum(1)).mean()
            print("counts", counts, "AP", ap.item(), "top positive budget",
                  int(truth[score.topk(int(truth.sum())).indices].sum()))
    print("COMPLETE")


if __name__ == "__main__":
    run()
