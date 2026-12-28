"""Same-tile, same-turn offers. Later decisions follow the 3241984 trajectory."""
import json
from math import exp
from statistics import median
from replay108501_review import ROOT


def review():
    samples = []
    for seed in range(110001, 110065):
        for seat in (1, 2):
            name = f"{seed}-{seat}.json"
            row = json.loads((ROOT/"test110101"/name).read_text())
            assert row["seen"] == json.loads((ROOT/"test110001"/name).read_text())["seen"]
            assert set(row["seen"]) == set(row["traces"])
            samples.append(row["traces"])
    for kind in ("b", "t"):
        traces = [s[kind] for s in samples if kind in s]
        print(kind, len(traces), "selected", sum(any(r[2] for r in t) for t in traces),
              "median offers", median(map(len, traces)))
        for alternative in (True, False):
            subset = [t for t in traces if (t[0][3]["3241984"][2] is not None) == alternative]
            print("same source alternative", alternative, len(subset), sum(any(r[2] for r in t) for t in subset))
        for key in ("236544", "543744", "1815552", "3241984"):
            first = [t[0][3][key] for t in traces]
            same = [v[2] for v in first if v[2] is not None]
            peaks = [max(exp(r[3][key][0]) for r in t) for t in traces]
            print(key, "median peak", median(peaks), "log odds vs end", median(v[1] for v in first),
                  "same source", len(same), median(same) if same else None)


if __name__ == "__main__":
    review()
