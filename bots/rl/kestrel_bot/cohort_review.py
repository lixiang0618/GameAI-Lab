"""Verify the outcome-selected HQ cohorts without pooling them as new games."""
import json
import math
from pathlib import Path


def audit(folder, field="cleared"):
    root = Path("outputs/kestrel/ccnu")
    expected = {}
    for source in ("hq63201", "fresh63301"):
        for p in (root / source).glob("*.json"):
            g = json.loads(p.read_text())
            if g["hq_turns"] and (g["result"] == "win" if folder == "clear63301" else g["reason"] == "hq_capture"):
                expected[p.name] = g["hq_turns"]
    if len(expected) != 7 or set(expected) != {p.name for p in (root / folder).glob("*.json")}:
        raise ValueError(folder)
    rows = []
    for name, turns in expected.items():
        data = json.loads((root / folder / name).read_text())
        if turns.keys() != data.keys():
            raise ValueError(name)
        for row in data.values():
            if not 0 <= row[field] <= row["samples"] == 32:
                raise ValueError(row)
            if not math.isclose(row["mass"], math.fsum(math.exp(sum(t)) for t in row["routes"])):
                raise ValueError(name)
            rows.append(row)
    for group in (rows, [r for r in rows if r["routes"]], [r for r in rows if r["mass"] < 1e-5]):
        print(folder, len(group), sum(r[field] > 0 for r in group), sum(r[field] for r in group), len(group)*32)


if __name__ == "__main__":
    for cohort in ("clear63301", "mass63301"):
        audit(cohort)
