"""Verify D350 paired games. Bootstrap whole seeds, including both seats."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path("outputs/kestrel/ccnu")
SCORE = {"win": 1, "loss": -1, "open": 0, "draw": 0}


def review(candidate=False, repeat=False):
    tag = "seat106401" if candidate else "credit78601"
    folder = ROOT / ("test106601" if candidate else "test106501")
    if repeat:
        folder = ROOT/('test106901' if candidate else 'test106801')
    if candidate and '--hq' in sys.argv:
        tag = 'hq107701'
        folder = ROOT/('test107901' if repeat else 'test107801')
    start = 106801 if repeat else 106501
    pin = sha256((ROOT/tag/"span512/step3569664.pt").read_bytes()).hexdigest()
    assert len(list(folder.glob("*.json"))) == 192
    assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text().splitlines()
    scores = {}
    for name in ("K", "B", "old"):
        games = []
        for seed in range(start, start+32):
            for seat in (1, 2):
                data = json.loads((folder/f"{seed}-{name}-{seat}.json").read_text())
                g = data["game"]
                assert (data["pin"], data["opponent"], g["seed"], g["seat"]) == (pin, name, seed, seat)
                n = max(g["moves"]) if name == "old" else g["steps"]
                assert n <= 8192 and (g["result"] != "open" or n == 8192)
                assert n <= 4096 or "4096" in g["marks"]
                games.append(g)
        print(tag, name, Counter((g["result"],g["reason"]) for g in games))
        print("seats", [Counter(g["result"] for g in games[i::2]) for i in range(2)])
        for mark in ("1024", "4096", "round200"):
            rows = [(g["marks"][mark],g["result"]) for g in games if mark in g["marks"]]
            if rows:
                print(mark, len(rows), Counter((m["hp"][0]>m["hp"][1], r) for m,r in rows))
        scores[name] = np.array([SCORE[g["result"]] for g in games]).reshape(32, 2)
    return scores


def compare(base, trial):
    n = len(base['old'])
    draws = np.random.default_rng(351).multinomial(n, [1/n]*n, 10000)
    for name, values in base.items():
        diff = trial[name] - values
        print(name, "net by seat", diff.sum(0), "total", diff.sum(),
              "95%", np.quantile(draws @ diff.sum(1), [.025, .975]))


if __name__ == "__main__":
    repeat = '--repeat' in sys.argv
    base = review(repeat=repeat)
    if "--paired" in sys.argv:
        compare(base, review(True, repeat))
        if repeat and "--combined" in sys.argv:
            def pooled(candidate):
                a, b = review(candidate), review(candidate, True)
                return {k: np.concatenate((a[k], b[k])) for k in a}
            control, candidate = pooled(False), pooled(True)
            print("Pooled exploratory comparison")
            for key in control:
                a, b = control[key], candidate[key]
                print(key, "wins", (a==1).sum(), (b==1).sum(),
                      "losses", (a==-1).sum(), (b==-1).sum(),
                      "new losses", ((a!=-1)&(b==-1)).sum(),
                      "avoided losses", ((a==-1)&(b!=-1)).sum())
            compare(control, candidate)
    elif "--self-test" in sys.argv:
        compare(base, base)
