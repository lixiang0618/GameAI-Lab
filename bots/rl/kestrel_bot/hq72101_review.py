from pathlib import Path
from collections import Counter
from statistics import median
import json

root = Path("outputs/kestrel/ccnu")
for result in ("loss","win"):
    stats = Counter()
    mass = []
    for seed in range(71901,71917):
        g,old = [json.loads((root/f"test{run}"/f"{seed}.json").read_text()) for run in (72101,72001)]
        assert g["digest"] == old["digest"] and g["turns"].keys() == old["turns"].keys()
        if g["result"] != result:
            continue
        for turn,e in g["turns"].items():
            opts = e.pop("options")
            assert e == old["turns"][turn]
            targets,chosen,kind,dst,hq,left = opts[-1]
            same = any(t[0]==chosen[0] for t in targets)
            assert not left
            stats[kind,same,dst==hq] += 1
            mass.append(sum(t[2] for t in targets))
            print(seed,turn,kind,chosen[:2],round(chosen[2],4),round(mass[-1],4))
    print(result,stats,median(mass))
