"""Breadth-first red turn 3 templates, with a bounded, replayable edge log."""
import gzip
import json
import os
from collections import Counter
from copy import copy


import psutil
from .distinct import BITS, RECORD, variants
from .resources import check
from .tree import OUTPUT, choices, start

LOG = OUTPUT / "third-red.jsonl.gz"
LIMIT = 200_000_000
STOP = LIMIT - 10_000_000
PROCESS = psutil.Process()


def rss():
    return PROCESS.memory_info().rss


def read_seat(seat):
    counts = Counter()
    rows = []
    with gzip.open(OUTPUT / f"seat-{seat}.gz", "rb") as f:
        while True:
            code, mask = RECORD.unpack(f.read(RECORD.size))
            if not mask:
                break
            n = (code.bit_length()+BITS-1)//BITS
            counts[n, mask] += 1
            if seat == 1:
                rows.append((tuple((code >> (BITS*i)) % (1 << BITS)
                                   for i in reversed(range(n))), mask))
        units = json.load(f)
    return rows, counts, units


def restore(g, units):
    g.units = list(map(copy, units))
    for i, u in enumerate(g.units):
        u.unit_id = i
    g._next_unit_id = len(units)
    g.player_gold[1] = 950 - sum(g.unit_data[u.type]["cost"] for u in units)
    g._invalidate_cache()


def run():
    if any((OUTPUT/"red3").glob("*.gz")):
        raise RuntimeError("Saved segments depend on this prefix. Use decision_space.window to resume.")
    check(LOG)
    _, blue, enemy = read_seat(2)
    min_blue = min(u["x"] + u["y"] for u in enemy if u)
    del enemy
    roots, red, units = read_seat(1)
    weights = {r: sum(n*len(variants(r,b)) for b,n in blue.items()) for r in red}
    assert sum(weights[r]*n for r,n in red.items()) == 5918957993
    g = start()
    for _ in range(4):
        g.end_turn()
    # Shared immutable unit snapshots. IDs are restored in local birth order.
    alphabet = [None]
    ids = {}

    def token(u):
        key = tuple((k, str(v)) for k,v in vars(u).items() if k != "unit_id")
        if key not in ids:
            ids[key] = len(alphabet)
            alphabet.append(copy(u))
        return ids[key]

    from reinforcetactics.core.unit import Unit
    for raw in units[1:]:
        u = Unit.__new__(Unit)
        vars(u).update(raw)
        token(u)
    assert len(alphabet) == len(units)
    # Shard to avoid a single large allocation when the hash table grows.
    tables = [{} for _ in range(256)]
    queue = []

    def put(row):
        table = tables[hash(row) % len(tables)]
        if row not in table:
            table[row] = len(queue)
            queue.append(row)
        return table[row]

    for i, (row, _) in enumerate(roots):
        if put(row) != i:
            raise ValueError("duplicate root")
    i = depth = edges = joint = 0
    boundary = len(queue)
    levels = []
    temp = LOG.with_suffix(".partial")
    reason = "complete"
    with gzip.open(temp, "wt", compresslevel=1) as out:
        while i < len(queue):
            if rss() >= STOP:
                reason = "memory"
                break
            if i % 128 == 0:
                if out.tell() >= 100_000_000:
                    reason = "output"
                    break
                check(LOG, out.tell())
            row = queue[i]
            restore(g, [alphabet[t] for t in row])
            # No opponent can block movement or enter attack range.
            assert all(min_blue-u.x-u.y > max(5, u.movement_range) for u in g.units)
            actions = choices(g)
            targets = []
            for e in actions:
                if e.kind == "end_turn":
                    targets.append(-1)
                else:
                    if e.kind not in ("move","create_unit","haste","attack_buff","defence_buff"):
                        raise ValueError(e)
                    child = e.apply(g)
                    targets.append(put(tuple(token(u) for u in child.units)))
            # Target order matches choices() on replay. -1 transfers to blue.
            out.write(json.dumps(targets, separators=(",",":"))+"\n")
            if depth == 0:
                joint += len(actions)*weights[len(row), roots[i][1]]
            edges += len(actions)
            i += 1
            if i == boundary:
                levels.append(i)
                boundary = len(queue)
                depth += 1
                print("layer", depth, i, edges, len(queue), rss(), flush=True)
    check(LOG, temp.stat().st_size)
    os.replace(temp, LOG)
    stats = dict(reason=reason, min_blue=min_blue, expanded=i, discovered=len(queue),
                 edges=edges, completed_cumulative=levels, next_boundary=boundary,
                 first_action_edges=joint, bytes=LOG.stat().st_size,
                 peak_bytes=getattr(PROCESS.memory_info(),"peak_wset",rss()))
    LOG.with_suffix(".stats.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__ == "__main__":
    run()
