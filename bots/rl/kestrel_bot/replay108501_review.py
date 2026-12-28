"""Contrast first observed enemy HQ occupation with early frozen B prefixes."""
import json
from statistics import median
from replay108401_review import ROOT


def first_contacts(name):
    lines = (ROOT / "replay108501.log").read_text().splitlines()
    assert "REPLAY_COMPLETE" in lines
    rows = [json.loads(s) for s in lines if s.startswith('["' + name + '"')]
    source = list(map(json.loads, (ROOT / name / "span512/metrics.jsonl").read_text().splitlines()))
    assert len(rows) == len(source) == 100
    active, contacts = {}, []
    for (_, b, digest, lanes), old in zip(rows, source):
        assert b == old["block"] and digest == old["digest"] and len(lanes) == 4
        assert sum(map(len, lanes)) == old["hq_occupied"]
        for i, (hits, lane) in enumerate(zip(lanes, old["lanes"])):
            assert lane["continued"] == (i in active)
            start = 0
            assert all(0 <= j < old["horizon"] for j, _ in hits)
            for p in lane["completed"] + ([lane] if lane["segment"] else []):
                end = start + p["segment"]["steps"]
                game = active.pop(i, [])
                for j, t in hits:
                    if start <= j < end:
                        assert t["seat"] == p["seat"]
                        game.append(t)
                if p is lane and lane["retained"]:
                    active[i] = game
                elif game:
                    contacts.append(game)
                start = end
            assert start == old["horizon"]
    return contacts + [g for g in active.values() if g]


def report(rows):
    print("contacts", len(rows), "median round", median(t["rounds"] for t in rows))
    for key in ("hp", "units"):
        delta = [t[key][0]-t[key][1] for t in rows]
        print(key, "median delta", median(delta), "ahead", sum(x > 0 for x in delta))


if __name__ == "__main__":
    for tag in ("credit78601", "seat106401"):
        games = [json.loads(f.read_text())[tag] for f in (ROOT/"test107001").glob("*-B.json")]
        assert len(games) == 128
        print(tag)
        report([x[0] for g in games if (x := [t for t in g["turns"] if t["enemy"] == 0])])
    for name, count in (("hq108101", 34), ("hq107701", 23)):
        games = first_contacts(name)
        assert len(games) == count
        report([g[0] for g in games])
        print("early", sum(g[0]["rounds"] <= 30 for g in games),
              "ever damaged during contact", sum(any(t["durability"] < t["maximum"] for t in g) for g in games))
