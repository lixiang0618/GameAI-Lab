"""Conservative episode coverage bounds from aggregate HQ counts."""
import json
from collections import Counter
from pathlib import Path


def review(name):
    rows = list(map(json.loads, (Path("outputs/kestrel/ccnu") / name / "span512/metrics.jsonl").read_text().splitlines()))
    assert [r["block"] for r in rows] == list(range(100))
    active = {}
    ends = {}
    blocks = []
    for i, row in enumerate(rows):
        games = set()
        for lane, data in enumerate(row["lanes"]):
            assert data["continued"] == (lane in active)
            parts = data["completed"] + [data]
            assert sum(p["segment"]["steps"] for p in parts) == row["horizon"]
            for j, part in enumerate(parts):
                n = part["segment"]["steps"]
                if not n:
                    continue
                key, age = active.pop(lane, ((i, lane, j), 0))
                assert part["age"] == age + n
                games.add(key)
                if part is data:
                    if data["retained"]:
                        active[lane] = key, age + n
                else:
                    ends[key] = part["reason"]
        blocks.append(games)
    # Disjoint candidate sets force distinct episodes. Each episode counted
    # in the upper bound needs a separate occupied frame in a compatible block.
    used = set()
    slots = {}
    for i, games in enumerate(blocks):
        count = rows[i]["hq_occupied"]
        if count and not games & used:
            used.update(games)
            slots[i] = True
    possible = {}
    for i, games in enumerate(blocks):
        for k in range(min(len(games), rows[i]["hq_occupied"])):
            for game in games:
                possible.setdefault(game, []).append((i, k))
    matched = {}

    def assign(game, seen):
        for slot in possible[game]:
            if slot in seen:
                continue
            seen.add(slot)
            if slot not in matched or assign(matched[slot], seen):
                matched[slot] = game
                return True
        return False

    for game in possible:
        assign(game, set())
    print(name, len(set.union(*blocks)), Counter(ends.values()), len(slots), len(matched),
          Counter(ends.get(g, "unknown") for g in possible))


if __name__ == "__main__":
    for run in ("hq107701", "hq108101"):
        review(run)
