"""Check route coverage against the two preceding engine probes."""
import json
import math
from pathlib import Path


def review():
    root = Path("outputs/kestrel/ccnu")
    files = list((root / "double63301").glob("*.json"))
    if len(files) != 7:
        raise ValueError(files)
    for path in sorted(files):
        prior = json.loads(path.read_text())
        hits = json.loads((root / "hits63301" / path.name).read_text())
        rows = json.loads((root / "mass63301" / path.name).read_text())
        if prior.keys() != rows.keys() or hits.keys() != rows.keys():
            raise ValueError(path)
        for turn, row in rows.items():
            best = prior[turn]["best"]
            lethal = any(h["after"] == 0 for h in hits[turn]["hits"]) or bool(best and best[-1]["after"] == 0)
            mass = math.fsum(math.exp(sum(t)) for t in row["routes"])
            if lethal != bool(row["routes"]) or not math.isclose(mass, row["mass"]):
                raise ValueError((path, turn))
            if not 0 <= row["cleared"] <= row["samples"] == 32:
                raise ValueError(row)
            print(path.stem, turn, len(row["routes"]), f"{mass:.5g}", row["cleared"])


if __name__ == "__main__":
    review()
