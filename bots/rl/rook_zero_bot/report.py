"""Read-only audit for a completed remote pilot."""
from collections import Counter
from pathlib import Path
import json
import sys


def read(file):
    rows = [json.loads(x) for x in file.read_text().splitlines() if x.startswith("{")]
    assert len(rows)==1, file
    r = rows[0]
    stats = r["stats"]
    assert sum(stats.get("split"+str(i),0) for i in range(3)) == stats["roots"]
    assert 0 < stats["replies"] <= stats["roots"]*5
    if r["result"] == "open":
        assert max(r["moves"]) == 8192
    else:
        assert r["result"] == ("draw" if r["winner"] is None else
                "win" if r["winner"] == (r["seat"] or 1) else "loss")
    return r


def report(root):
    training = [read(root/f"{s}.log") for s in range(115901,115905)]
    assert [(r["seed"],r["seat"]) for r in training] == [(s,0) for s in range(115901,115905)]
    print("self",Counter(r["result"] for r in training),sum((Counter(r["stats"]) for r in training),Counter()))
    if (root/"fit.log").exists():
        print((root/"fit.log").read_text())
    if (root/"eval.done").exists():
        results = {}
        for s in range(116001,116005):
            for p in (1,2):
                row = read(root/f"eval{s}_{p}.log")
                assert (row["seed"],row["seat"]) == (s,p)
                results[s,p] = row["result"]
        print("paired",Counter(results.values()),results)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
