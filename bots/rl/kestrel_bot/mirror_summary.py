"""Frozen mirror audit, seat-one results, paired by seed across weights."""
from collections import Counter
import json
from pathlib import Path
import sys
from lead_pairs import paired
from lead_summary import classify


def report(path):
    lines = path.read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    steps = (3323904, 3241984)
    first = int(path.stem.removeprefix("mirror"))
    seeds = range(first, first+64)
    data = {(r["seed"],r["step"]): r for r in rows}
    assert len(data) == len(rows) and set(data) == {(s,k) for s in seeds for k in steps}
    for r in rows:
        assert r["seat"] == 1 and max(r["moves"]) <= 8192
        assert r["result"] in ("win","loss","open","draw")
        if r["result"] == "open":
            assert max(r["moves"]) == 8192
        if r["leader"] is not None:
            a = r["trace"][0]
            assert a["p"] == r["leader"] and a["n"] >= max(2*a["enemy"], a["enemy"]+10)
    for step in steps:
        group = [data[s,step] for s in seeds]
        c = Counter(r["result"] for r in group)
        print(step, c, "resolved p", paired(c["win"],c["loss"]),
              Counter(r["leader"] for r in group), Counter(map(classify, group)))
    for field in ("result", "leader"):
        print(field, Counter(tuple(data[s,k][field] for k in steps) for s in seeds))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
