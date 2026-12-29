"""Paired last opportunities and actual low-health actions."""
from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path
import sys
from early_summary import read


def report(root):
    rows = read(root/"last115601.log")
    groups, counts = defaultdict(list), Counter()
    for (s,p), row in rows.items():
        for c in row["clerics"]:
            side = "new" if c["p"] == p else "old"
            last = c.pop("last", None)
            if last:
                groups["last"].append(last)
                groups[side].append(last)
                counts["multiple"] += c.pop("frames") > 1
            for kind, dual, scores in c.pop("acted", []):
                counts[side,kind,dual] += 1
                if dual:
                    assert scores == last
                    groups["acted"].append(scores)
                    groups["acted"+side].append(scores)
                    groups[s//100].append(scores)
    assert len(rows) == 192 and rows == read(root/"choice115502.log")
    print(counts)
    for k, items in groups.items():
        print(k,len(items),[round(100*mean(x[i][j] for x in items),2)
                            for i in range(2) for j in range(3)])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
