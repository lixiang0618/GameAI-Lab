"""Audit actual opening exposure and inherited matches in four-lane experiments."""
from collections import Counter
import json
from pathlib import Path
from random import Random
from .pair_openings import opening as pair_opening
from .training_openings import opening
from .shift_openings import opening as shift_opening, rare_opening


def review(arm):
    root = Path("outputs/kestrel/ccnu") / arm / "batch2048"
    rows = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 120
    active = [None]*4
    actions, starts = Counter(), Counter()
    by_opponent = Counter()
    for j, row in enumerate(rows):
        assert row["block"] == j and len(row["lanes"]) == 4 and row["horizon"] == 512
        for i, lane in enumerate(row["lanes"]):
            assert lane["continued"] == (active[i] is not None)
            rng = Random(930000 + row.get("seed_offset", 0) + j*4 + i)
            exposure = Counter()
            for game in lane["completed"] + ([lane] if lane["cut"] else []):
                if active[i] is None:
                    seat = rng.choice((1, 2))
                    if j >= 80 and arm in ("seats66501", "seats66601"):
                        seat = 1 + i % 2
                    seed = rng.randrange(100000, 900000)
                    board = opening(seed)[0] if j >= 80 and arm.startswith("terrain") else "valley"
                    if j >= 80 and arm.startswith("shift"):
                        board = (rare_opening if arm == "shift68701" else shift_opening)(seed)[0]
                    if j >= 80 and arm in ("pair77501","pair77801") and game["version"] != "K":
                        board = pair_opening(seed)[0]
                    active[i] = (seat, board, j, 0)
                    if j >= 80:
                        starts[board, seat] += 1
                seat, board, start, age = active[i]
                assert seat == game["seat"]
                if game is not lane:
                    assert board == game["board"]
                size = game["age"] - age
                assert 0 < size <= 512
                exposure[board] += size
                if j >= 80:
                    by_opponent[game["version"], seat] += size
                    actions["inherited" if start < 80 else board, seat] += size
                active[i] = (seat, board, start, game["age"]) if game is lane else None
            assert sum(exposure.values()) == 512 and dict(exposure) == lane["board_steps"]
    assert sum(actions.values()) == 81920
    if arm in ("mixk70001", "pair77501", "pair77801"):
        print(arm, "carried steps", sum(n for (b,_),n in actions.items() if b=="inherited"),
              "K steps", sum(n for (v,_),n in by_opponent.items() if v=="K"))
    print(arm, "opponent actions", by_opponent)
    print(arm, "starts", starts, "actions", actions)


if __name__ == "__main__":
    import sys
    for arm in sys.argv[1:] or ("long65401", "credit65501", "base65801", "retry65801"):
        review(arm)
