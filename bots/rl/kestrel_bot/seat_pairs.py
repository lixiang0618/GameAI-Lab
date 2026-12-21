"""Check seat asymmetry separately for each opponent using paired archived games."""
from collections import Counter
from .cross66001_review import read, BOARDS


def paired(rows, board, opponent):
    pairs = Counter()
    early = Counter()
    for (seed, layout, seat, opp), first in rows.items():
        if (layout, seat, opp) != (board, 1, opponent):
            continue
        second = rows[seed, layout, 2, opp]
        assert first["base"] == second["base"]
        pairs[first["result"], second["result"]] += 1
        for g in (first, second):
            assert g["stop"] is None and g["result"] in ("win", "loss")
            if len(g["trace"]) < 2:
                early[g["seat"], "ended"] += 1
                continue
            snap = g["trace"][1]
            assert sum(snap["moves"]) == 512
            hp, enemy = snap["hp"]
            early[g["seat"], "lead"] += int(hp > enemy)
    assert sum(pairs.values()) * 12 == len(rows)
    return (pairs["win","loss"], pairs["loss","win"],
            early[1,"lead"], early[2,"lead"], early[1,"ended"] + early[2,"ended"])


if __name__ == "__main__":
    print("first-only wins, second-only wins, HP leads at 512 by seat, already finished")
    for archives, branches in [((65501,65601,65901), ("long65401","credit65501")),
                               ((66001,65801), ("base65801","retry65801"))]:
        games = read(archives, branches, (65501,65601,65801))
        for branch, rows in zip(branches, games.values(), strict=True):
            for board in BOARDS:
                print(branch, board, *(paired(rows, board, opp) for opp in ("old","segment")))
