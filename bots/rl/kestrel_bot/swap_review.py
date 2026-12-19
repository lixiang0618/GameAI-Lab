"""Paired HQ responses at 0.8 vs 1.0, grouped by original game."""
import json
from collections import Counter
from pathlib import Path

root = Path("outputs/kestrel/ccnu")
seen = set()
for cohort in ("clear63301", "mass63301"):
    total = Counter()
    for p in sorted((root / cohort).glob("*.json")):
        pair = [json.loads((root / folder / p.name).read_text())
                for folder in ("engage63301", "swap63301")]
        if p.stem.endswith("-1.0"):
            pair.reverse()
        else:
            assert p.stem.endswith("-0.8")
        cold, normal = pair
        assert cold.keys() == normal.keys() == json.loads(p.read_text()).keys()
        game = Counter()
        for turn, c in cold.items():
            n = normal[turn]
            assert c["base"] == n["base"] and c["initial"] == n["initial"]
            seeds = set(range(c["base"], c["base"] + 128))
            assert not seen & seeds and len(c["rows"]) == len(n["rows"]) == 128
            seen.update(seeds)
            for a, b in zip(c["rows"], n["rows"]):
                for r in (a, b):
                    assert 0 <= r["hp"] <= c["initial"] and (r["hp"] == 0) == r["cleared"]
                for key, hp in (("clear", 1), ("damage", c["initial"])):
                    game[key, a["hp"] < hp, b["hp"] < hp] += 1
        total.update(game)
        print(p.name, *(game[k, True, False] - game[k, False, True] for k in ("clear", "damage")))
    print(cohort, total)
assert len(seen) == 6400
