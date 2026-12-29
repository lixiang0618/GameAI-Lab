"""Pool unit-turns across the final twenty matched rounds."""
import json
from pathlib import Path
import sys


def summarize(path):
    lines = Path(path).read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    assert sorted(r["seed"] for r in rows) == [113408, 113411, 113412]
    print("seed capped units offered used moved post_move fired_after attacks")
    for capped in (True, False):
        total = [0]*7
        for row in rows:
            p = row["moves"].index(8192)+1
            if not capped:
                p = 3-p
            turns = [x for x in row["trace"] if x[1] == p]
            assert len(turns) == 20 and turns[-1][0]-turns[0][0] == 19
            for _, _, n, o, u, m, a, f, hits in turns:
                assert f <= a <= min(m, o) and f <= u <= o <= n and u <= hits
            sums = list(map(sum, zip(*(x[2:] for x in turns))))
            print(row["seed"], capped, *sums)
            total = [a+b for a, b in zip(total, sums)]
        print("total", capped, *total)


if __name__ == "__main__":
    summarize(sys.argv[1])
