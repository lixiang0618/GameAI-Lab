"""Next observed friendly turn after the first HQ attack window."""
from collections import Counter
from hq107001_review import root, json

counts = Counter()
for path in root.glob("*.json"):
    games = json.loads(path.read_text())
    events = json.loads((root.parent/"test107101"/path.name).read_text())
    subset = json.loads((root.parent/"test107401"/path.name).read_text())
    for tag, hits in events.items():
        game = games[tag]
        first = hits[0][0]
        later = next((t for t in game["turns"] if t["rounds"] > first), None)
        if later is None:
            state = "unobserved"
        else:
            assert later["rounds"] == first+1
            options = [h for h in hits if h[0]==first+1]
            if later["enemy"]:
                assert not options
                state = "vacant"
            else:
                state = "taken" if any(h[3] for h in options) else "unused" if options else "no attack"
        counts[path.stem[-1],game["reason"],tag in subset,state] += 1
assert sum(counts.values())==118
assert sum(n for (_,_,flag,_),n in counts.items() if flag)==71
for k,v in sorted(counts.items()):
    print(*k,v)
