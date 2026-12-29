"""Compare static attack-square capacity with realized attacks in matched turns."""
import json
import sys
from pathlib import Path


def read(path):
    lines = path.read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    assert sorted(r["seed"] for r in rows) == [113408, 113411, 113412]
    return {r["seed"]: r for r in rows}


def report(path):
    baseline = read(path.with_name("contact113702.log"))
    rows = read(path)
    print("units stay move matched_move union matched_union attackers above_capacity_turns")
    for capped in (True, False):
        pooled = []
        for seed, row in rows.items():
            turns = []
            assert len(row["trace"]) == 40
            for x, y in zip(row["trace"], baseline[seed]["trace"]):
                assert x[:3] == y[:3]
                t, p, n, stay, move, m, union, c = x
                assert max(stay, m) <= c <= union <= n and m <= move <= union
                if (row["moves"][p-1] == 8192) == capped:
                    turns.append([*x[2:], y[4], int(y[4] > c)])
            assert len(turns) == 20
            print(seed, capped, *map(sum, zip(*turns)))
            pooled.extend(turns)
        print("total", capped, *map(sum, zip(*pooled)))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
