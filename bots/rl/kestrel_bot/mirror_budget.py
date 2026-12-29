"""Matched fixed-budget diagnostics. Open games remain censored."""
from pathlib import Path
from statistics import median
import json
import sys
from lead_pairs import paired


def report(root):
    total = [0, 0]
    for first in (114801, 114901):
        lines = (root/f"mirror{first}.log").read_text().splitlines()
        assert "COMPLETE" in lines
        rows = [json.loads(l) for l in lines if l.startswith("{")]
        data = {(r["seed"], r["step"]):r for r in rows}
        steps = (3323904,3241984)
        seeds = range(first,first+64)
        assert len(rows) == len(data) == 128
        for step in steps:
            group = [data[s,step] for s in seeds]
            assert all(r["leader"] in (1,2) for r in group)
            print(first,step,"median lead round",median(r["trace"][0]["t"] for r in group),
                  "median observed end",median(r["end"] for r in group),
                  "resolved by 4096/6144/8192",*[sum(r["result"] in ("win","loss")
                  and max(r["moves"]) <= k for r in group) for k in (4096,6144,8192)])
        for s in seeds:
            x,y = [data[s,step]["result"] == "open" for step in steps]
            if x != y:
                total[int(y)] += 1
    print("only new/only old open",total,paired(*total))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
