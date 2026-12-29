"""One vote per cleric-turn, with a second check weighting seeds equally."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import sys
from early_summary import read


def report(root):
    rows = read(root/"choice115502.log")
    prior = read(root/"cleric115401.log")
    assert len(rows) == 192
    groups = defaultdict(list)
    for (s,p), row in rows.items():
        for c in row["clerics"]:
            if "scores" in c:
                scores = c.pop("scores")
                assert all(0 <= x <= 1 for pair in scores for x in pair)
                for group in ("all", "new" if c["p"] == p else "old", s//100):
                    groups[group].append((s,scores))
    assert rows == prior
    for group, items in groups.items():
        seeds = defaultdict(list)
        for s, (a,b) in items:
            seeds[s].append(a[2]-b[2])
        print(group,len(items),len(seeds),sum(a[2]>b[2] for _,(a,b) in items),
              [round(100*mean(x[i][j] for _,x in items),2) for i in range(2) for j in range(3)],
              round(100*mean(map(mean,seeds.values())),2))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
