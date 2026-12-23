import json
from pathlib import Path
root=Path("outputs/kestrel/ccnu")
for seed in range(71901,71917):
    g=json.loads((root/"test72001"/f"{seed}.json").read_text())
    old=json.loads((root/"test71901"/f"{seed}-2-B-base.json").read_text())
    assert g["seed"]==seed and g["digest"]==old["digest"] and g["result"]==old["result"]
    events=list(g["turns"].values())
    rows=[x for e in events for x in e["responses"]]
    print(seed,g["result"],len(events),sum(e["offered"]>0 for e in events),
          sum(e["attacks"] for e in events),
          sum("paralyze" in x[1] for x in rows),
          sum(x[2]=="paralyze" and x[3] for x in rows),
          sum(bool(x[1]) and x[2]=="end_turn" for x in rows))
