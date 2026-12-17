"""Summarize league outcomes by actual opponent, including budget resets."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(rows):
    totals=defaultdict(Counter)
    versions=defaultdict(Counter)
    seats=defaultdict(Counter)
    extended=defaultdict(Counter)
    for r in rows:
        if not r.get("archive"):
            continue
        for g in r["completed"]:
            if not g["finish"]:
                seats[g["group"]][f'{g.get("seat","unknown")}:{g["result"]}']+=1
                if g.get("age",0)>4607:
                    extended[g["group"]][g["result"]]+=1
                totals[g["group"]][g["result"]]+=1
                versions[g["version"]][g["result"]]+=1
        if r["cut"] and not r["retained"] and r["age"]>=r["continuation_limit"]:
            seats[r["group"]][f'{r.get("seat","unknown")}:open']+=1
            if r["age"]>4607:
                extended[r["group"]]["open"]+=1
            totals[r["group"]]["open"]+=1
            versions[r["version"]]["open"]+=1
    return dict(groups=dict(totals),versions=dict(versions),seats=dict(seats),beyond_old_budget=dict(extended))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("metrics",type=Path)
    parser.add_argument("run")
    args=parser.parse_args()
    with args.metrics.open(encoding="utf-8") as stream:
        rows=(json.loads(line) for line in stream)
        print(json.dumps(summarize(r for r in rows if
            r.get("archive","").startswith(f"league/{args.run}/")),indent=2))
