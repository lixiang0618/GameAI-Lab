"""First consecutive enemy occupancy per friendly factory, censored at round 18."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path('outputs/kestrel/ccnu')


def episodes(events):
    for site in events["0"]:
        active = []
        status = "censored"
        for t in range(18):
            r = events[str(t)][site]
            if r["owner"]==1 and r["occupant"]==-1:
                active.append((t,r))
            elif active:
                status = "lost" if r["owner"]!=1 else "clear"
                break
        if active:
            yield site,status,active


def main():
    root = ROOT/"test82101"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    files = list(root.glob("*.json"))
    assert len(files)==165
    groups = defaultdict(Counter)
    seen = set()
    for file in files:
        data = json.loads(file.read_text())
        seen.add((data["source"],data["path"]))
        ev = data["events"]
        assert len(ev)==18
        for site,status,active in episodes(ev):
            c = groups[status]
            c["n"] += 1
            c["win"] += data["result"]=="win"
            for key in ("offered","attacked"):
                c[key] += any(r[key] for t,r in active)
                c["first_"+key] += active[0][1][key]>0
    assert len(seen)==165
    for key,c in groups.items():
        print(key,dict(c))


if __name__=="__main__":
    main()
