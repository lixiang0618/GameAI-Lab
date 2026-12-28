"""Audit paired immediate HQ losses. Bits are K, then frozen 3241984."""
import json
from collections import Counter
from replay108501_review import ROOT


def review():
    root = ROOT / "test109501"
    sources = [p for run in ("test109101", "test109301")
               for p in (ROOT / run).glob("*.json") if json.loads(p.read_text())["eligible"]]
    assert {p.name for p in sources} == {p.name for p in root.glob("*.json")} and len(sources) == 28
    total = Counter()
    signs = Counter()
    for path in sources:
        row = json.loads((root / path.name).read_text())
        assert row["value"] == json.loads(path.read_text())["value"]
        pairs = Counter(row["pairs"])
        assert set(pairs) <= {"00", "01", "10", "11"} and sum(pairs.values()) == 128
        assert all(isinstance(n, int) and n >= 0 for n in pairs.values())
        total.update(pairs)
        signs["K higher" if pairs["10"] > pairs["01"] else
              "tie" if pairs["10"] == pairs["01"] else "old higher"] += 1
    print(total, signs)


if __name__ == "__main__":
    review()
