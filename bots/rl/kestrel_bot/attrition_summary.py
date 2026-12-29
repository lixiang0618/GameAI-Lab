import json
from pathlib import Path
import sys
from statistics import mean


def report(path):
    lines = Path(path).read_text().splitlines()
    games = [json.loads(l) for l in lines if l.startswith("[1")]
    assert "COMPLETE" in lines
    assert [(g[0], g[1]) for g in games] == [(s,p) for s in range(113201,113217) for p in (1,2)]
    for seat in (0, 1, 2):
        for outcome in ("win", "loss"):
            rows = [g[3] for g in games if g[2] == outcome and (not seat or seat == g[1])]
            for t in (10, 20, 40):
                values = []
                for key in ("buy", "defender", "counter", "attack_"):
                    values.append(round(mean(sum(d.get(key+"0",0)-d.get(key+"1",0)
                                             for d in r[:t//10]) for r in rows), 2))
                print(seat, outcome, t, len(rows), values)


if __name__ == "__main__":
    report(sys.argv[1])
