"""No lookahead: a lead must be observed before either seat hits the budget."""
from collections import Counter
from pathlib import Path
import sys
from early_summary import read


def report(root):
    games = read(root/"cross115001.log")
    early = read(root/"budget115101.log")
    assert games.keys() == early.keys() and len(games) == 64
    for cap in (4096, 8192):
        counts, results = Counter(), Counter()
        for key, r in games.items():
            obs = early[key]
            if obs["leader"] is not None:
                assert obs["leader"] == r["leader"] and max(obs["moves"]) < 4096
            else:
                assert max(obs["moves"]) == 4096
            p = obs["leader"] if cap == 4096 else r["leader"]
            group = "none" if p is None else "new" if p == r["seat"] else "old"
            outcome = r["result"] if max(r["moves"]) <= cap else "open"
            counts[group,outcome] += 1
            results[outcome] += 1
        print(cap, results, counts)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
