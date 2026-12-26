"""Paired outcomes by original episode and seat."""
from collections import Counter
from factory82101_review import ROOT, json, episodes

root = ROOT/"test82201"
assert "TEST_COMPLETE" in (ROOT/"test82201_retry.log").read_text().splitlines()
counts = Counter()
seats = Counter()
sources = set()
for file in (ROOT/"test82101").glob("*.json"):
    data = json.loads(file.read_text())
    for site,status,active in episodes(data["events"]):
        t,r = active[0]
        if not r["offered"] or r["attacked"]:
            continue
        pair = json.loads((root/f"{site}-{file.name}").read_text())
        a,b = pair["runs"]
        assert pair["status"]==status and pair["action"][3]==int(site)
        assert a["result"]==data["result"]
        assert all(a[k]==b[k] for k in ("seed","seat","opponent"))
        counts[status,a["result"],b["result"]] += 1
        seats[a["seat"],a["result"],b["result"]] += 1
        sources.add(file.name)
assert sum(counts.values())==len(list(root.glob("*.json")))==44
print(counts,seats,len(sources))
