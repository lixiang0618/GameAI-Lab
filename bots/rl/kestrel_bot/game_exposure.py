"""Reconstruct last-40-batch game exposure, including games crossing the boundary."""
from collections import Counter
import json
from pathlib import Path
from .seat_weight import actor_weights


def audit(arm):
    path = Path("outputs/kestrel/ccnu") / arm / "batch2048/metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 120
    active = [None] * 4
    raw, weighted = Counter(), Counter()
    age_mass = Counter()
    terminal = [0, 0.]
    late = [0, 0., 0.]
    for j, row in enumerate(rows):
        lanes = row["lanes"]
        assert row["block"] == j and len(lanes) == 4 and row["horizon"] == 512
        weights, log = actor_weights(lanes, 512)
        if arm in ("weight69601", "weight69801"):
            assert row.get("seat_weight") == (log if j >= 80 else None)
        segments = []
        for i, lane in enumerate(lanes):
            assert lane["continued"] == (active[i] is not None)
            pos = i * 512
            for k, game in enumerate(lane["completed"] + ([lane] if lane["cut"] else [])):
                key, start = active[i] or ((i, j, k, game["seat"]), 0)
                assert game["seat"] == key[-1]
                end = game["age"]
                n = end - start
                assert 0 < n <= 512
                if j >= 80:
                    segments.append((key, start, end, game is not lane))
                    raw[key] += n
                    weighted[key] += sum(weights[pos:pos+n])
                    tail = max(0, end - max(start, 4096))
                    late[0] += tail
                    late[1] += sum(weights[pos+n-tail:pos+n])
                pos += n
                active[i] = (key, end) if game is lane else None
            assert pos == (i+1)*512
        if j >= 80:
            # Offline-only counterfactual. Use age known before each action.
            parts = [(key, start, finished, [4096 / (4096 + age) for age in range(start, end)])
                     for key, start, end, finished in segments]
            scale = 2048 / sum(sum(part) for _, _, _, part in parts)
            for key, start, finished, part in parts:
                age_mass[key] += scale * sum(part)
                late[2] += scale * sum(part[max(0, 4096-start):])
                if finished:
                    terminal[0] += len(part)
                    terminal[1] += scale * sum(part)
    print(arm, "finishing segments raw/age", terminal)
    print(arm, "games", len(raw), "late raw/seat/age", late)
    for label, mass in (("raw", raw), ("weighted", weighted), ("age", age_mass)):
        assert abs(sum(mass.values()) - 81920) < 1e-6
        print(label, "top4", round(sum(x for _, x in mass.most_common(4)), 2),
              "by seat", [round(sum(x for key, x in mass.items() if key[-1] == s), 2)
                          for s in (1, 2)])


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ("long65401", "base65801", "anchor69001", "anchor69401"):
        audit(name)
