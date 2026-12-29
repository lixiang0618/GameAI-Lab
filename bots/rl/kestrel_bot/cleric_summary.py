"""Compare cleric unit-turn opportunities with attack-level outcomes."""
from pathlib import Path
import sys
from early_summary import read


def report(root):
    data = read(root/"cleric115401.log")
    prior = read(root/"exchange115301.log")
    assert len(data) == 192 and data.keys() == prior.keys()
    for key, row in data.items():
        assert all(row[k] == v for k, v in prior[key].items())
        assert sum(len(c["hits"]) for c in row["clerics"]) == sum(
            e[2] == "C" for e in row["events"])
    print("batch new hp turns attack heal both attacked healed | hits dead kills follow dead_follow can_heal")
    for batch in (0,114301,114401,115001):
        for new in (True, False):
            units = [c for (s,p), r in data.items() if not batch or batch <= s < batch+32
                     for c in r["clerics"] if (c["p"] == p) == new]
            for hp in ("all","low",2):
                def matches(x):
                    return hp == "all" or (x <= 2 if hp == "low" else x == hp)
                subset = [c for c in units if matches(c["hp"])]
                hits = [h for c in units for h in c["hits"] if matches(h["hp"])]
                print(batch,new,hp,len(subset),sum(c["attack"] for c in subset),
                      sum(c["heal"] for c in subset),sum(c["attack"] and c["heal"] for c in subset),
                      sum(bool(c["hits"]) for c in subset),sum(bool(c["heals"]) for c in subset),
                      len(hits),sum(h["dead"] for h in hits),sum(h["kill"] for h in hits),
                      sum(h["follow"] for h in hits),sum(h["dead"] and h["follow"] for h in hits),
                      sum(h["can_heal"] for h in hits))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
