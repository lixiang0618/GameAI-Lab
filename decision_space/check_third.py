"""Check the saved BFS log without loading the graph into memory."""
from array import array
import gzip
import json
from random import Random

from .third import LOG, read_seat, restore
from .tree import choices, start
from .resources import check
from reinforcetactics.core.unit import Unit


def unit(raw):
    u = Unit.__new__(Unit)
    vars(u).update(raw)
    return u


def verify(samples=128):
    check(LOG)
    stats = json.loads(LOG.with_suffix(".stats.json").read_text())
    roots, _, units = read_seat(1)
    parents = array("I", range(len(roots)))
    slots = array("H", [0])*len(roots)
    edges = count = 0
    with gzip.open(LOG, "rt") as f:
        for i,line in enumerate(f):
            assert i < len(parents)
            targets = json.loads(line)
            assert targets.count(-1) == 1
            for slot,t in enumerate(targets):
                assert -1 <= t <= len(parents)
                if t == len(parents):
                    parents.append(i)
                    slots.append(slot)
            count += 1
            edges += len(targets)
    assert (count,edges,len(parents)) == (stats["expanded"],stats["edges"],stats["discovered"])
    rng = Random(31)
    wanted = set(rng.sample(range(count),min(samples,count)))
    wanted.update(x-1 for x in stats["completed_cumulative"])
    wanted.add(count-1)
    with gzip.open(LOG, "rt") as f:
        for i,line in enumerate(f):
            if i not in wanted:
                continue
            path = []
            j = i
            while j >= len(roots):
                path.append(slots[j])
                j = parents[j]
            g = start()
            for _ in range(4):
                g.end_turn()
            restore(g, [unit(units[k]) for k in roots[j][0]])
            for slot in reversed(path):
                g = choices(g)[slot].apply(g)
            legal = choices(g)
            targets = json.loads(line)
            assert len(legal) == len(targets)
            assert all((e.kind=="end_turn") == (t==-1) for e,t in zip(legal,targets))
            for e in legal:
                e.apply(g)
    print("verified",count,edges,len(parents),"replayed",len(wanted))


if __name__ == "__main__":
    verify()
