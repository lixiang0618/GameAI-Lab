"""Check trace coverage against the paired K / historical PPO rollouts."""
from collections import Counter
from statistics import median
import json
from replay108501_review import ROOT


def review():
    paths = sorted((ROOT / "test109601").glob("*.json"))
    assert len(paths) == 28
    rows = []
    for path in paths:
        pairs = Counter(json.loads((ROOT / "test109501" / path.name).read_text())["pairs"])
        data = json.loads(path.read_text())
        assert len(data) == 128 and Counter(f"{int(r[0])}0" for r in data) == pairs
        assert all(0 <= p <= 1 and (n or p == 0) for _, _, n, p in data)
        rows.extend(data)
    for captured in (True, False):
        subset = [r for r in rows if r[0] == captured]
        peaks = [p for _, _, n, p in subset if n]
        print(captured, len(subset), len(peaks), Counter(r[1] for r in subset),
              "peak median/max", (median(peaks), max(peaks)) if peaks else None)


if __name__ == "__main__":
    review()
def panel_review():
    paths = sorted((ROOT / "test109701").glob("*.json"))
    assert len(paths) == 28
    rows = []
    for path in paths:
        prior = json.loads((ROOT / "test109601" / path.name).read_text())
        samples = json.loads(path.read_text())
        assert len(samples) == 16
        for i, (k, policies) in enumerate(samples):
            assert [k, *policies["old"][1:]] == prior[i]
            if k:
                rows.append(policies)
    print("K captures", len(rows))
    for name in rows[0]:
        data = [r[name] for r in rows]
        peaks = [p for _, _, n, p in data if n]
        print(name, "legal", len(peaks), "captures", sum(r[0] for r in data),
              Counter(r[1] for r in data), median(peaks), max(peaks))


if __name__ == "__main__":
    import sys
    if "--panel" in sys.argv:
        panel_review()
