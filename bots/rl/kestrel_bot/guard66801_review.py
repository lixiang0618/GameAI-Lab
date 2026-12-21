"""Inspect transitions into observed enemy occupation, one observation per game per cut."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def review(first=66801):
    groups = defaultdict(Counter)
    for file in (Path("outputs/kestrel/ccnu") / f"test{first}").glob("*.json"):
        g = json.loads(file.read_text())
        rows = [r for _, r in sorted(g["snapshots"].items(), key=lambda p: int(p[0]))]
        entries = [i for i, r in enumerate(rows) if r["guard"] == -1 and
                   (not i or rows[i-1]["guard"] != -1)]
        label = "hq" if g["reason"] == "hq_capture" and g["result"] == "loss" else g["result"]
        for cut, i in zip(("first", "last"), (entries[:1] + entries[-1:])):
            c = groups[g["opponent"], label, cut]
            c["games"] += 1
            if not i or "can_enter" not in rows[i-1]:
                c["missing"] += 1
                continue
            r = rows[i-1]
            assert not r["entered"] or r["can_enter"]
            for key in ("can_enter", "entered", "left"):
                c[key] += r[key]
            c["guarded"] += r["last_guard"] == 1
            c["unused"] += r["can_enter"] and not r["entered"]
    for key, counts in sorted(groups.items()):
        print(key, counts)


if __name__ == "__main__":
    review()
