"""Verify warrior crossings against D434, count exits and subsequent far turns."""
from collections import Counter
from pathlib import Path
import sys
from capacity_summary import read


def report(path):
    baseline = read(path.with_name("distance114001.log"))
    total, duration, hp = Counter(), Counter(), Counter()
    for seed, row in read(path).items():
        ref = baseline[seed]
        assert row["moves"] == ref["moves"]
        events = {(t, uid): data for t, uid, data in row["trace"]}
        assert len(events) == len(row["trace"])
        seen, previous, counts, spans = set(), {}, Counter(), Counter()
        for t, p, _, units in ref["trace"]:
            if row["moves"][p-1] != 8192:
                continue
            now = {}
            for uid, kind, gap, *_ in units:
                if kind != "W":
                    continue
                if gap <= 0:
                    now[uid] = "near"
                elif uid in previous:
                    if previous[uid] == "near":
                        why = events[t, uid][0]
                        if why == "self":
                            hp[events[t, uid][3]] += 1
                        seen.add((t, uid))
                        counts[why] += 1
                    else:
                        why = previous[uid]
                    now[uid] = why
                    spans[why] += 1
            previous = now
        assert seen == events.keys()
        total.update(counts)
        duration.update(spans)
        print(seed, counts, spans)
    assert sum(duration.values()) == 343
    print(total, duration, hp)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
