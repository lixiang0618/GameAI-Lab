"""Count paired changes in actual player-one outcome."""
from collections import Counter
from pathlib import Path
import json

root = Path("outputs/kestrel/ccnu")
for model in (1, 2):
    pairs = Counter()
    for p in (root / "flag63801").glob(f"*-{model}.json"):
        a, b = (json.loads((root / folder / p.name).read_text()) for folder in ("seat63801", "flag63801"))
        assert b["experiment"] == "flag63801"
        assert all(a[k] == b[k] for k in ("seat", "base", "seed", "board", "checkpoint", "replicate"))
        assert all(g["result"] in ("win", "loss") for g in (a, b))
        pairs[tuple((g["result"] == "win") == (g["seat"] == 1) for g in (a, b))] += 1
    assert sum(pairs.values()) == 48
    print(model, pairs)
