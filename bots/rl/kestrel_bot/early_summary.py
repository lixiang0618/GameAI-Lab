"""Fixed checkpoints at start of seat one's turn, before any moves."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
import json
import sys


def read(path):
    lines = path.read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    data = {(r["seed"], r["seat"]): r for r in rows}
    assert len(data) == len(rows)
    return data


def report(root):
    early = read(root/"early114501.log")
    assert len(early) == 128
    groups = defaultdict(list)
    for start in (114301, 114401):
        leads = read(root/f"lead{start}.log")
        assert set(leads) == {(s,p) for s in range(start,start+32) for p in (1,2)}
        for key, row in leads.items():
            r = early[key]
            assert not r["over"] and [x[0] for x in r["trace"]] == [5,10,20,40]
            first = row["trace"][0]
            for t, buys, deaths, hp in r["trace"]:
                before = (t,1) < (first["t"], first["p"])
                b, d, h = [x[1]-x[0] for x in (buys, deaths, hp)]
                for group in (start, "total", "seat"+str(key[1])):
                    groups[group,t].append((before,b,d,b-d,h))
    for (group,t), data in groups.items():
        pre = [v for v in data if v[0]]
        def stats(rows):
            return [round(mean(col),3) for col in list(zip(*rows))[1:]]
        print(group,t,len(data),len(pre),stats(data),stats(pre))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
