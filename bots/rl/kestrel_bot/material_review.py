"""Describe early material leads in archived games without scoring live actions."""
from collections import Counter
from .cross66001_review import read


def review(rows, step):
    counts = Counter()
    for g in rows.values():
        assert g["stop"] is None and g["result"] in ("win", "loss")
        trace = g["trace"]
        if len(trace) <= step // 512:
            counts["ended"] += 1
            continue
        snap = trace[step // 512]
        assert sum(snap["moves"]) == step
        h, other = snap["hp"]
        u, enemy = snap["units"]
        group = ("ahead" if h > other and u > enemy else
                 "behind" if h < other and u < enemy else "mixed")
        counts[group] += 1
        counts[group + "_win"] += int(g["result"] == "win")
        counts["rounds"] += snap["rounds"]
    assert sum(counts[k] for k in ("ended", "ahead", "behind", "mixed")) == len(rows)
    return counts


if __name__ == "__main__":
    starts = (65501, 65601, 65801)
    for archives, branches in [((65501, 65601, 65901), ("long65401", "credit65501")),
                               ((66001, 65801), ("base65801", "retry65801"))]:
        games = read(archives, branches, starts)
        for step in (512, 1024, 2048):
            for model, rows in games.items():
                print(branches[0], model, step, review(rows, step))
            paired = Counter()
            for key, a in games["control"].items():
                b = games["credit"][key]
                if all(review({key: g}, step)["behind"] for g in (a, b)):
                    paired[a["result"], b["result"]] += 1
            print("both behind", step, paired)
