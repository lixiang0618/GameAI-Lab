"""First round with an HQ attack available, one observation per prefix."""
from collections import Counter, defaultdict
from statistics import median
from hq107001_review import root, json

groups = defaultdict(list)
ends = defaultdict(Counter)
for path in root.glob("*.json"):
    def load(tag):
        return json.loads((root.parent/f"test{tag}"/path.name).read_text())
    game, events, prior, traces = map(load,(107001,107101,107201,107301))
    assert traces.keys()==prior.keys()
    for tag, rows in traces.items():
        retain = [r.pop("retain") for r in rows]
        assert rows==prior[tag]
        e = events[tag]
        indices = [i for i,v in enumerate(e) if v[0]==e[0][0]]
        moved = [i for i in indices if retain[i] is not None]
        state = "no move"
        if moved:
            i = moved[0]
            r = retain[i]
            state = "mover" if r["mover"] else "ally" if r["team"] else "none"
            assert r["team"] == any(e[j][1]==e[i][1]+1 for j in indices)
        run = next((j for j in indices if e[j][1]!=e[0][1]+j),len(indices))
        if not any(e[j][3] for j in indices):
            last = indices[-1]
            label = "mover left" if retain[last] is not None else rows[last]["chosen"]
            ends[path.stem[-1],game[tag]["reason"]][label] += 1
        groups[path.stem[-1],game[tag]["reason"]].append((state, run, len(indices),
            any(e[j][3] for j in indices)))
assert sum(map(len,groups.values()))==118
for key, data in sorted(groups.items()):
    print(key,ends[key]); print(key,Counter((s,h) for s,_,_,h in data), "median contiguous, total",
          median(r[1] for r in data),median(r[2] for r in data))
