"""Check asymmetric decision caps against completed historical duels."""
from collections import Counter
import json
from pathlib import Path


def review(root):
    for batches in ((77601,77701,77901), (78401,78501,78701,78801)):
        counts = Counter()
        for batch in batches:
            folder = root / f"test{batch}"
            assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text()
            files = sorted(folder.glob("*-old-*.json"))
            assert len(files) == (48 if batch == 77601 else 96)
            for file in files:
                r = json.loads(file.read_text())
                assert r["reference"] == "control_v1/step3241984.pt" and len(r["games"]) == 2
                for g in r["games"].values():
                    counts["games"] += 1
                    i = g["seat"] - 1
                    assert i in (0,1)
                    if max(g["moves"]) <= 8192:
                        continue
                    who = "learner" if g["moves"][i] > 8192 else "other"
                    frame = max((f for f in g["trace"] if max(f["moves"]) <= 8192),
                                key=lambda f: sum(f["moves"]))
                    assert 7680 < max(frame["moves"]) <= 8192
                    leading = all(frame[k][0] > frame[k][1] for k in ("units","hp"))
                    counts[who, leading, g["result"]] += 1
                    counts["both"] += min(g["moves"]) > 8192
        print(batches, counts)


if __name__ == "__main__":
    review(Path("outputs/kestrel/ccnu"))
