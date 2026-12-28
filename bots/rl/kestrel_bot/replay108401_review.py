"""Validate frozen replay against archived metrics and join episode fragments."""
import json
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path("outputs/kestrel/ccnu")


def episodes(name):
    lines = (ROOT / "replay108401.log").read_text().splitlines()
    assert "REPLAY_COMPLETE" in lines
    rows = [json.loads(s) for s in lines if s.startswith('["' + name + '"')]
    original = list(map(json.loads, (ROOT / name / "span512/metrics.jsonl").read_text().splitlines()))
    assert len(rows) == len(original) == 100
    active = {}
    games = []
    for (_, b, digest, lanes), old in zip(rows, original):
        assert b == old["block"] and digest == old["digest"]
        total = 0
        for i, lane in enumerate(lanes):
            assert lane["continued"] == (i in active)
            for p in lane["completed"] + ([lane] if lane["segment"] else []):
                key = (p["version"], p["seat"])
                g = active.pop(i, dict(key=key, frames=0, first=None, age=0, result="open"))
                assert g["key"] == key and g["age"] + p["segment"]["steps"] == p["age"]
                frames = p.pop("hq_frames")
                first = p.pop("hq_first_in_segment")
                assert (first is None) == (frames == 0)
                if first:
                    assert g["age"] < first <= p["age"]
                    g["first"] = g["first"] or first
                g["age"] = p["age"]
                total += frames
                g["frames"] += frames
                if p is lane:
                    assert lane["retained"]
                    active[i] = g
                else:
                    g["result"] = p["result"] if p["reason"] == "elimination" else p["reason"]
                    games.append(g)
        assert total == old["hq_occupied"] and lanes == old["lanes"]
    return games + list(active.values())


def report(games):
    hit = [g for g in games if g["frames"]]
    print(len(games), len(hit), sum(g["frames"] for g in hit),
          median(g["first"] for g in hit) if hit else None, Counter(g["result"] for g in hit))


if __name__ == "__main__":
    all_games = []
    for run in ("hq107701", "hq108101"):
        games = episodes(run)
        report(games)
        all_games.extend(games)
    for field in (0, 1):
        for value in sorted({g["key"][field] for g in all_games}):
            print(value, end=" ")
            report([g for g in all_games if g["key"][field] == value])
    gaps = [g["age"] - g["first"] for g in all_games if g["frames"]]
    print("remaining decisions", min(gaps), median(gaps), max(gaps), sum(n <= 512 for n in gaps))
    print("unoccupied", Counter(g["result"] for g in all_games if not g["frames"]))
