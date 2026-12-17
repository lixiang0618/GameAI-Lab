"""Count conservative, ID-preserving Valley states after four handovers."""
from collections import Counter
from copy import copy
from functools import lru_cache
import json
import gzip
import os
from struct import Struct
from random import Random

from .audit_rounds import advance, load_graph
from .resources import check
from .tree import OUTPUT, choices, np, start

PATH = OUTPUT / "two-rounds.json.gz"
BITS = 15
RECORD = Struct('<QB')


def signature(u):
    # Preserve all unit fields except global ID, reconstructed by birth order.
    return tuple(sorted((k, repr(v)) for k, v in vars(u).items() if k != "unit_id"))


class Tokens:
    def __init__(self, player):
        self.game = start()
        self.game.current_player = player
        self.ids = {}
        self.units = [None]

    def token(self, u):
        key = signature(u)
        if key not in self.ids:
            i = len(self.units)
            if i >= 1 << BITS:
                raise OverflowError("unit alphabet exceeds packing budget")
            self.ids[key] = i
            self.units.append(u)
        return self.ids[key]

    @lru_cache(32768)
    def recruit(self, kind, dst):
        g = self.game
        g.units = []
        g.action_history.clear()
        g.player_gold[g.current_player] = 1000
        return self.token(g.create_unit(kind, *dst))

    @lru_cache(32768)
    def refresh(self, i):
        # No status effects on red or first-round recruits in this opening.
        u = copy(self.units[i])
        u.can_move = u.can_attack = True
        u.original_x, u.original_y = u.x, u.y
        u.has_moved = u.is_hasted = u.haste_refreshed = False
        u.distance_moved = 0
        return self.token(u)

    @lru_cache(32768)
    def move(self, i, dst):
        u = copy(self.units[i])
        u.move_to(*dst)
        u.can_move = u.haste_refreshed = False
        return self.token(u)

    @lru_cache(32768)
    def cast(self, kind, i, j):
        a, b = copy(self.units[i]), copy(self.units[j])
        g = self.game
        if i == j:
            b = a
        g.units = [a] if i == j else [a, b]
        g.action_history.clear()
        if not getattr(g, kind)(a, b):
            raise ValueError((kind, i, j))
        return self.token(a), self.token(b)

    def step(self, row, e):
        kind, src, dst, unit, _ = e
        if kind == "create_unit":
            return row + (self.recruit(unit, tuple(dst)),)
        positions = {(self.units[i].x, self.units[i].y): k for k, i in enumerate(row)}
        k = positions[tuple(src)]
        changed = list(row)
        if kind == "move":
            changed[k] = self.move(row[k], tuple(dst))
        else:
            j = positions[tuple(dst)]
            changed[k], changed[j] = self.cast(kind, row[k], row[j])
        return tuple(changed)


def local(graph, seat, tokens, output):
    nodes = graph["nodes"]
    root = graph["roots"][seat]

    @lru_cache(None)
    def size(i):
        return sum(1 if e[-1] == -1 else size(e[-1]) for e in nodes[i])

    n = size(root)
    size.cache_clear()
    check(PATH)
    if n > 16_000_000:
        raise MemoryError("opening exceeds preflight allocation")
    data = np.empty(n, dtype=np.uint64)
    index = 0

    def visit(i, row, first=-1, acted=False):
        nonlocal index
        for e in nodes[i]:
            if e[0] != "end_turn":
                visit(e[-1], tokens.step(row, e), first, True)
            elif first == -1:
                visit(e[-1], tuple(map(tokens.refresh, row)), len(row))
            else:
                if index % 65536 == 0:
                    check(PATH)
                final = row if seat else tuple(map(tokens.refresh, row))
                if len(final) > 4 or first > 2:
                    raise OverflowError("unexpected opening")
                code = 0
                for t in final:
                    code = (code << BITS) | t
                data[index] = (code << 3) | (2 * first + acted)
                index += 1

    visit(root, ())
    assert index == n
    data.sort(kind="heapsort")
    groups = Counter()
    previous, mask = 0, 0
    for k, value in enumerate(data):
        if k % 262144 == 0:
            check(PATH, output.tell())
            if output.tell() >= 100*1024**2:
                raise MemoryError("index budget reached")
        code = int(value) >> 3
        if code != previous:
            if mask:
                output.write(RECORD.pack(previous, mask))
                groups[((previous.bit_length()+BITS-1)//BITS, mask)] += 1
            previous, mask = code, 0
        mask |= 1 << (int(value) & 7)
    output.write(RECORD.pack(previous, mask))
    groups[((previous.bit_length()+BITS-1)//BITS, mask)] += 1
    return n, groups


def variants(red, blue):
    # Each mask records all (first recruitment count, second turn active) pairs.
    nr, mr = red
    nb, mb = blue
    result = set()
    for r in range(4):
        for b in range(6):
            if mr & (1 << r) and mb & (1 << b):
                a, c = r//2, b//2
                order = "R"*a + "B"*c + "R"*(nr-a) + "B"*(nb-c)
                quiet = 1 if b%2 else 2 if r%2 else 3 if c else 4
                result.add((order, quiet))
    return result


def audit(graph, books, samples=500):
    rng = Random(19)
    for _ in range(samples):
        g = start()
        a, b = graph["roots"]
        rows = [(), ()]
        seat = 0
        while (a,b) != (-1,-1):
            options = graph["nodes"][(a,b)[seat]]
            e = rng.choice(options)
            legal = choices(g)
            action = next(x for x in legal if
                          [x.kind,list(x.src or ()) or None,list(x.dst or ()) or None,x.unit] == e[:-1])
            g = action.apply(g)
            if e[0] != "end_turn":
                rows[seat] = books[seat].step(rows[seat], e)
            a,b,seat = advance(a,b,seat,e)
            if e[0] == "end_turn":
                rows[seat] = tuple(map(books[seat].refresh, rows[seat]))
            for s in (0,1):
                actual = [signature(u) for u in g.units if u.player == s+1]
                assert actual == [signature(books[s].units[i]) for i in rows[s]]
            assert [u.unit_id for u in g.units] == list(range(len(g.units)))


def save_index(graph, seat, book):
    if any((OUTPUT/"red3").glob("*.gz")):
        raise RuntimeError("Saved segments depend on this prefix. Use decision_space.window to resume.")
    # At most 16M records are considered, refuse writes over 100 MiB.
    path = OUTPUT / f"seat-{seat+1}.gz"
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wb", compresslevel=1) as out:
        n, groups = local(graph, seat, book, out)
        out.write(RECORD.pack(0, 0))  # zero mask separates the token dictionary
        out.write(json.dumps([vars(u) if u else None for u in book.units]).encode())
    check(tmp, tmp.stat().st_size)
    recovered = Counter()
    with gzip.open(tmp, "rb") as src:
        prev = -1
        while True:
            code, mask = RECORD.unpack(src.read(RECORD.size))
            if not mask:
                break
            assert code > prev
            prev = code
            recovered[((code.bit_length()+BITS-1)//BITS, mask)] += 1
        assert json.load(src) == [vars(u) if u else None for u in book.units]
    assert recovered == groups
    os.replace(tmp, path)
    return n, recovered


if __name__ == "__main__":
    graph = load_graph()
    books = [Tokens(1), Tokens(2)]
    audit(graph, books)
    r, red = save_index(graph, 0, books[0])
    b, blue = save_index(graph, 1, books[1])
    totals = Counter()
    for x, nx in red.items():
        for y, ny in blue.items():
            for _, quiet in variants(x,y):
                totals[quiet] += nx*ny
    print(json.dumps(dict(histories=r*b, red_rows=sum(red.values()), blue_rows=sum(blue.values()),
                          states=sum(totals.values()), by_quiet=totals), indent=2))
