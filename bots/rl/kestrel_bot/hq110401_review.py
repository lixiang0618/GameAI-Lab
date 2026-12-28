"""Separate capture readiness and best individual move score from move count."""
from collections import Counter, defaultdict
from statistics import median
from replay108501_review import ROOT
import json


def review():
    root = ROOT / "test110401"
    assert len(list(root.glob("*.json"))) == 128
    groups = defaultdict(list)
    for path in root.glob("*.json"):
        row = json.loads(path.read_text())
        details = row.pop("details")
        assert row == json.loads((ROOT/"test110301"/path.name).read_text())
        for kind, record in row["seen"].items():
            nxt = record.get("next", {})
            offered = nxt.get("present") and "seize" in nxt["options"]
            assert bool(offered) == (kind in details)
            if not offered:
                continue
            trace = details[kind]
            assert trace[0]["moves"] > 0
            assert trace[0]["finish"] == (trace[0]["hp"] >= nxt["hp"])
            groups[kind, trace[0]["finish"]].append(trace)
    assert sum(map(len, groups.values())) == 107
    for key, traces in sorted(groups.items()):
        print(key, len(traces), Counter(t[-1]["selected"] for t in traces))
        for tag, entries in (("start", [t[0] for t in traces]),
                             ("acting", [t[-1] for t in traces if t[-1]["selected"]])):
            gaps = [e["gap"] for e in entries if e["moves"]]
            print(tag, len(gaps), median(gaps) if gaps else None, sum(g < 0 for g in gaps))


if __name__ == "__main__":
    review()
