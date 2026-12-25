"""Audit learner-only action cutoffs in frozen paired duels."""
from collections import Counter
from itertools import product
from pathlib import Path
import json


def review(folder):
    assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text()
    assert len(list(folder.glob("*.json"))) == 128
    first = int(folder.name[4:])
    caps = (4096, 8192, 12288)
    counts, exposure, total = Counter(), Counter(), Counter()
    for ref, seed, seat in product(("extend64201", "tether64501"), range(first,first+32), (1,2)):
        pair = json.loads((folder / f"{seed}-{ref}-{seat}.json").read_text())
        assert set(pair) == {"78301", "78601"}
        for trial, g in pair.items():
            assert (g["seed"], g["seat"]) == (seed, seat)
            if first == 79001:
                assert g["board"] == ("forward" if seed%2 else "open")
            moves = g["moves"]
            own = moves[seat-1]
            result = g["result"]
            assert max(moves) <= 16384 and result in ("win","loss","open")
            assert (result == "open") == (g["stop"] == "decisions")
            frames = g["learner_frames"]
            assert set(map(int, frames)) == {n for n in caps if own > n}
            total["all learner actions"] += own
            total[trial, result] += 1
            total["rounds>200"] += g["round"] > 200
            for cap in caps:
                if own <= cap:
                    total[cap, "only opponent"] += max(moves) > cap
                    continue
                f = frames[str(cap)]
                lead = all(f[k][0] > f[k][1] for k in ("units", "hp"))
                counts[cap, lead, result] += 1
                total[cap, "extra learner actions"] += own-cap
                if cap == 8192:
                    exposure[trial, ref, seat, result] += 1
                    print(seed, ref, trial, seat, f["rounds"], f["units"], f["hp"], own, result)
    print(total)
    print(counts)
    print(exposure)


if __name__ == "__main__":
    import sys
    review(Path("outputs/kestrel/ccnu") / ("test79001" if "--transfer" in sys.argv else "test78901"))
