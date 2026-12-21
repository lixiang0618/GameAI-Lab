"""Audit three matched replays. Alternative actions are diagnostics only."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review():
    folders = [Path(f"outputs/kestrel/ccnu/test{i}") for i in (66801, 66901, 67001)]
    assert all(len(list(f.glob("*.json"))) == 192 for f in folders)
    triples, changes, totals = Counter(), Counter(), Counter()
    for board, seed, opp, seat in product(("valley", "forward", "open"), range(66801, 66817), ("B", "K"), (1, 2)):
        name = f"{board}-{seed}-{opp}-{seat}.json"
        games = [json.loads((f / name).read_text()) for f in folders]
        for g in games:
            g.pop("seconds")
            assert (g["board"], g["seed"], g["opponent"], g["seat"]) == (board, seed, opp, seat)
            assert g["checkpoint"] == "long65401/batch2048/step3569664.pt"
        a, b, c = games
        def events(g):
            return [(t, r["probe"]) for t, r in g["snapshots"].items() if "probe" in r]
        if not events(b):
            assert a == b == c, name
            totals["unchanged"] += 1
        else:
            (t, p), = events(b)
            (u, q), = events(c)
            assert t == u and all(p[k] == q[k] for k in ("step", "original", "mass")), name
            assert q["original"] != q["alternative"]
            assert q["alternative"][0] != 1 or q["alternative"][3] != p["alternative"][3]
            def prefix(g):
                return {i: r for i, r in g["snapshots"].items() if int(i) < int(t)}
            assert prefix(a) == prefix(b) == prefix(c)
            totals["matched"] += 1
        outcomes = tuple("W" if g["result"] == "win" else g["reason"] for g in games)
        triples[opp, *outcomes] += 1
        if outcomes[0] != outcomes[2]:
            changes[board, seat, outcomes[2]] += 1
    print(totals, triples, changes, sep="\n")


if __name__ == "__main__":
    review()
