"""Verify disjoint seed ranges and HQ outcomes against previous cohorts."""
import json
from collections import Counter
from pathlib import Path

root = Path("outputs/kestrel/ccnu")
seen = set()
files = set()
for cohort in ("clear63301", "mass63301"):
    counts = Counter()
    for p in (root / cohort).glob("*.json"):
        assert p.name not in files
        files.add(p.name)
        old = json.loads(p.read_text())
        new = json.loads((root / "engage63301" / p.name).read_text())
        assert old.keys() == new.keys()
        for turn, state in new.items():
            seeds = set(range(state["base"], state["base"] + 128))
            assert not seen & seeds and len(state["rows"]) == 128
            seen.update(seeds)
            outcomes = Counter()
            for r in state["rows"]:
                assert 0 <= r["hp"] <= state["initial"] and (r["hp"] == 0) == r["cleared"]
                outcomes["clear" if r["cleared"] else "hurt" if r["hp"] < state["initial"] else "same"] += 1
            for label in ("all", "route" if old[turn]["routes"] else "other", state["initial"]):
                counts[label, "states"] += 1
                for k, n in outcomes.items():
                    counts[label, k] += n
    for label in dict.fromkeys(k[0] for k in counts):
        print(cohort, label, *(counts[label, k] for k in ("states", "clear", "hurt", "same")))
assert len(files) == 14 and len(seen) == 6400
