"""Count casualties by victim type, pairing both seats before resampling."""
from collections import Counter
from pathlib import Path
from random import Random
import sys
from early_summary import read


def report(root):
    rows = read(root/"exchange115301.log")
    starts = (114301, 114401, 115001)
    seeds = [s for start in starts for s in range(start, start+32)]
    assert set(rows) == {(s,p) for s in seeds for p in (1,2)}
    totals = Counter()
    for (s,seat), row in rows.items():
        deaths, counters = [0,0], [0,0]
        for p,t,a,h,b,k,lost,dealt in row["events"]:
            for owner, unit, counter, dead in ((p,a,1,h==lost),(3-p,b,0,k==dealt)):
                if dead:
                    deaths[owner-1] += 1
                    counters[owner-1] += counter
                    for group in [unit,"all"] + (["nonC"] if unit != "C" else []):
                        totals[s,group,owner==seat,counter] += 1
        assert deaths == row["trace"][-1][3] and counters == row["trace"][-1][5]
    for start in starts:
        buys = [sum(rows[s,p]["trace"][-1][2][p-1 if new else 2-p]
                    for s in range(start,start+32) for p in (1,2)) for new in (True,False)]
        print(start, "new/old purchases", buys)
    print("group new_direct new_counter old_direct old_counter batch_deltas positive negative CI/game")
    for group in sorted({k[1] for k in totals}):
        cols = [[totals[s,group,new,c] for s in seeds] for new in (True,False) for c in (0,1)]
        diffs = [a+b-c-d for a,b,c,d in zip(*cols)]
        batches = [diffs[i:i+32] for i in range(0,96,32)]
        rng = Random(456)
        boot = sorted(sum(sum(rng.choices(b,k=32)) for b in batches)/192 for _ in range(5000))
        print(group,*map(sum,cols),list(map(sum,batches)),sum(x>0 for x in diffs),
              sum(x<0 for x in diffs),round(boot[125],3),round(boot[4874],3))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
