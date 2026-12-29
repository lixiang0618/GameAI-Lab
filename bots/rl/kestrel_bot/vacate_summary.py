"""Cross-check all D436 self exits and separate same-turn reuse from attacks."""
from collections import Counter
from pathlib import Path
import sys
from capacity_summary import read


def report(path):
    baseline = read(path.with_name("exit114102.log"))
    total = Counter()
    for seed, row in read(path).items():
        expected = sorted((e[-1], uid) for _, uid, e in baseline[seed]["trace"] if e[0] == "self")
        assert [(r["step"], r["uid"]) for r in row["trace"]] == expected
        counts = Counter()
        for r in row["trace"]:
            assert 0 <= r["alt"] < r["options"]
            assert not r["fire"] or r["filled"]
            opportunity = bool(r["stay"] or r["alt"])
            counts.update(n=1, stay=int(r["stay"]), alt=int(bool(r["alt"])),
                          available=int(opportunity), filled=int(r["filled"]),
                          fire=int(r["fire"]), available_without_fire=int(opportunity and not r["fire"]))
        print(seed, counts)
        total.update(counts)
    assert total["n"] == 53
    print(total)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
