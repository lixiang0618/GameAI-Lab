from collections import Counter
from statistics import median
from pathlib import Path
import json

root = Path("outputs/kestrel/ccnu/test72101")
for outcome in ("loss","win"):
    mass, kinds, actions = [], Counter(), Counter()
    for seed in range(71901,71917):
        g = json.loads((root/f"{seed}.json").read_text())
        if g["result"] != outcome:
            continue
        for turn,e in g["turns"].items():
            targets,chosen,kind,dst,hq,left = e["options"][0]
            hp = next(r[4] for r in e["responses"] if r[1])
            p = sum(t[2] for t in targets)
            mass.append(p)
            kinds.update(t[1] for t in targets)
            actions[kind] += 1
            print(seed,turn,hp,''.join(t[1] for t in targets),kind,chosen[1],round(p,6),round(chosen[2],6))
    print(outcome,median(mass),kinds,actions)
