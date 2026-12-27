"""Report by prefix, not by decision, to avoid overcounting long occupations."""
from collections import Counter, defaultdict
from statistics import median
from hq107001_review import root, json

groups = defaultdict(list)
for path in root.glob("*.json"):
    game = json.loads(path.read_text())
    traces = json.loads((root.parent/"test107201"/path.name).read_text())
    events = json.loads((root.parent/"test107101"/path.name).read_text())
    assert traces.keys()==events.keys()
    for tag, rows in traces.items():
        assert rows and [r["step"] for r in rows]==[e[1] for e in events[tag]]
        first = rows[0]
        same = [r for e,r in zip(events[tag],rows) if e[0]==events[tag][0][0]]
        key = path.stem[-1], game[tag]["reason"]
        groups[key].append((first, same))
assert sum(map(len, groups.values()))==118
for k, pairs in sorted(groups.items()):
    print(k,len(pairs),Counter(f["chosen"] for f,_ in pairs))
    print("median hq,other",*[format(median(f[key] for f,_ in pairs),".3g") for key in ("hq","other")])
    print("first round HQ, competing attacks, same-source competing attacks",
          *[sum(any(r["chosen"]==a and (not check or r["same_source"]) for r in same)
                for _,same in pairs) for a,check in (("hq",False),("attack",False),("attack",True))])
    print("first window peak median", median(max(r["hq"] for r in same) for _,same in pairs),
          "same-source move",sum(any(r["chosen"]=="move" and r["same_source"] for r in same) for _,same in pairs))
