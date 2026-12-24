"""Compare openings after both players have completed N turns."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean, median
import json

root = Path("outputs/kestrel/ccnu")
assert "TEST_COMPLETE" in (root/"test76501.log").read_text()
rows = []
for batch,offset,board,seat in product((75801,76201,76401),range(8),("forward","valley","open"),(1,2)):
    name = f"{batch+offset}-{board}-{seat}.json"
    g = json.loads((root/"test76501"/name).read_text())
    base = json.loads((root/f"test{batch}"/name).read_text())["base"]
    assert g["trace"]==base["trace"][:len(g["trace"])]
    assert (g["result"],g["seat"])==(base["result"],seat)
    turns = []
    for i,e in enumerate(g["events"]):
        assert e["side"]==len(turns)%2+1
        if e["action"]=="end_turn":
            turns.append(i)
    for n in (5,10,15,20):
        if len(turns)<2*n:
            continue
        events = g["events"][:turns[2*n-1]+1]
        last = events[-1]
        assert last["rounds"]==n
        first = next((e for e in events if e["action"]=="attack"),None)
        def stats(side,j):
            buys = [e["recruit"] for e in events if e["side"]==side and e["action"]=="create_unit"]
            gold = events[turns[2*n-3+side]]["gold"]
            return len(buys),len(buys)-last["units"][j],gold,buys.count("W")
        diff = [a-b for a,b in zip(stats(seat,0),stats(3-seat,1))]
        behind = all(last[k][0]<last[k][1] for k in ("units","hp"))
        rows.append((n,board,seat,g["result"]=="win",behind,diff,
                     first and first["side"]==seat,first and first["rounds"]+1,batch))
for n,board,seat in product((5,10,15,20),("forward","valley","open"),(1,2)):
    group = [r for r in rows if r[:3]==(n,board,seat)]
    if not group:
        continue
    print(n,board,seat,len(group),[round(mean(x),2) for x in zip(*(r[5] for r in group))],
          "behind",sum(r[4] for r in group),sum(r[4] and r[3] for r in group),
          "first",[(sum(r[6]==v for r in group),sum(r[6]==v and r[3] for r in group)) for v in (True,False)],
          median([r[7] for r in group if r[7]] or [0]))

for batch in (75801,76201,76401):
    sample = [r for r in rows if r[-1]==batch]
    print(batch,Counter((r[6],r[3]) for r in sample if r[0]==10))
