from pathlib import Path
import json
from statistics import median
root=Path("outputs/kestrel/ccnu")
for outcome in ("loss","win"):
    data=[]
    for seed in (71903,71904,71908,71909,71912,71915):
        a,b=[json.loads((root/f"test{i}"/f"{seed}.json").read_text()) for i in (72101,72201)]
        rows=[e.pop("first") for e in b["turns"].values()]
        assert a==b
        if a["result"]==outcome:
            data.extend(rows)
    for name,col in zip(("champ","old","anchor","long","mixk"),zip(*data)):
        print(outcome,name,len(col),median(x for x,y,z in col),median(x/y for x,y,z in col if y),sum(z>x for x,y,z in col))
