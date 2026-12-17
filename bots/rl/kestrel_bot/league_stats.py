"""Summarize league outcomes by actual opponent, including budget resets."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def sustained_lead(samples):
    """Screen for persistent numerical superiority, never adjudicate a game."""
    if len(samples)<5:
        return "insufficient"
    for side,label in enumerate(("own","enemy")):
        if all(p[k][side]>=2*max(1,p[k][1-side])
               for p in samples[-5:] for k in ("hp","units")):
            return label
    return "neither"


def credit_stats(rows):
    """Count direct terminal reward coverage, excluding critic bootstrap."""
    stats=Counter()
    exposure=Counter()
    for r in rows:
        if not r.get("archive"):
            continue
        parts=r["completed"]+([r] if r.get("cut") else [])
        if not parts or any("steps" not in (p.get("segment") or {}) for p in parts):
            continue
        stats["updates"]+=1
        if not r["completed"]:
            stats["bootstrap_only_updates"]+=1
        for p in parts:
            n=p["segment"]["steps"]
            stats["steps"]+=n
            group="finish" if p.get("finish") else p["group"]
            exposure[group]+=n
            if p is not r:
                stats[p["result"]+"_segment_steps"]+=n
                stats["terminal_segment_steps"]+=n
    return dict(stats=stats,steps_by_group=exposure)


def summarize(rows):
    rows=list(rows)
    cohorts=defaultdict(Counter)
    def record_history(game,result):
        if game["group"]!="history":
            return
        stem=Path(game["version"]).stem
        bucket="unknown"
        if stem.startswith("step") and stem[4:].isdigit():
            bucket=str(int(stem[4:])//1_000_000)+"M"
        cohorts[bucket][result]+=1
    totals=defaultdict(Counter)
    versions=defaultdict(Counter)
    seats=defaultdict(Counter)
    extended=defaultdict(Counter)
    from collections import deque
    trail=deque(maxlen=5)
    lead=Counter()
    previous=None
    actions=defaultdict(Counter)
    conversion=defaultdict(Counter)
    ahead=Counter()
    for r in rows:
        if not r.get("archive"):
            continue
        same=r.get("continued") and previous==r.get("update",0)-1
        if not same:
            ahead.clear()
        if same and len(trail)==5:
            # Only the first segment continues the previous position. Classify
            # from past observations, never from the segment's outcome.
            segment=(r["completed"] or [r])[0].get("segment")
            if segment:
                label=sustained_lead(list(trail))
                actions[label].update(segment)
                actions[label]["segments"]+=1
                if label=="own":
                    ahead.update(segment)
                    ahead["segments"]+=1
        if not same or r["completed"]:
            if ahead and r["completed"] and not r["completed"][0]["finish"]:
                bucket=conversion[r["completed"][0]["result"]]
                bucket.update(ahead)
                bucket["games"]+=1
            ahead.clear()
            trail.clear()
        previous=r.get("update")
        if r.get("position"):
            trail.append(r["position"])
        else:
            trail.clear()
        for g in r["completed"]:
            if not g["finish"]:
                record_history(g,g["result"])
                seats[g["group"]][f'{g.get("seat","unknown")}:{g["result"]}']+=1
                if g.get("age",0)>4607:
                    extended[g["group"]][g["result"]]+=1
                totals[g["group"]][g["result"]]+=1
                versions[g["version"]][g["result"]]+=1
        if r["cut"] and not r["retained"] and r["age"]>=r["continuation_limit"]:
            record_history(r,"open")
            if ahead:
                conversion["open"].update(ahead)
                conversion["open"]["games"]+=1
                ahead.clear()
            lead[sustained_lead(list(trail))]+=1
            seats[r["group"]][f'{r.get("seat","unknown")}:open']+=1
            if r["age"]>4607:
                extended[r["group"]]["open"]+=1
            totals[r["group"]]["open"]+=1
            versions[r["version"]]["open"]+=1
    # The checkpoint does not serialize the carried engine state. A retained
    # tail may resume in a live process, but is lost on process restart.
    tail=None
    if rows and rows[-1].get("archive") and rows[-1].get("retained"):
        tail={k:rows[-1].get(k) for k in ("update","group","version","age","seat","position")}
    return dict(history_by_million_steps=dict(cohorts),retained_tail=tail,credit=credit_stats(rows),
                lead_segments_by_outcome=dict(conversion),actions_after_lead=dict(actions),
                open_lead=dict(lead),groups=dict(totals),versions=dict(versions),
                seats=dict(seats),beyond_old_budget=dict(extended))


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
