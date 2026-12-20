"""Offline layout audit. Count shortest orthogonal HQ paths with only water blocked."""
from collections import Counter, deque
from itertools import combinations
from .training_openings import VALLEY, PAIRS, opening


def paths(board):
    start, end = (1, 1), (13, 13)
    assert board[1][1] == "h_1" and board[13][13] == "h_2"
    queue = deque([start])
    depth, ways = {start: 0}, Counter({start: 1})
    while queue:
        y, x = queue.popleft()
        for p in ((y+1,x), (y-1,x), (y,x+1), (y,x-1)):
            i, j = p
            if not (0 <= i < 15 and 0 <= j < 15) or board[i][j] == "w":
                continue
            distance = depth[y,x] + 1
            if p not in depth:
                depth[p] = distance
                queue.append(p)
            if depth[p] == distance:
                ways[p] += ways[y,x]
    return depth[end], ways[end]


def audit():
    initial = [r[:] for r in VALLEY]
    expected = {mask for k in (0, 2, 4) for mask in combinations(PAIRS, k)}
    seen = {}
    for seed in range(10000):
        name, b = opening(seed)
        assert (name, b) == opening(seed)
        mask = tuple((i,j) for i,j in PAIRS if b[i][j] == "p")
        assert name == {0:"valley", 2:"partial2", 4:"partial4"}[len(mask)]
        changed = set(mask) | {(14-i,14-j) for i,j in mask}
        assert all(b[i][j] == ("p" if (i,j) in changed else t)
                   for i,row in enumerate(initial) for j,t in enumerate(row))
        if mask not in seen:
            seen[mask] = paths(b)
    assert initial == VALLEY and set(seen) == expected
    for k in (0, 2, 4):
        values = [v for mask,v in seen.items() if len(mask) == k]
        print(k, len(values), min(values), max(values))
    print("open", paths([["p" if t=="w" else t for t in row] for row in VALLEY]))


if __name__ == "__main__":
    audit()
