"""Audit frozen round robin with each score from the left player's perspective."""
from collections import Counter
from itertools import product
from statistics import median
from pathlib import Path
import json


def review(first=64701):
    root = Path(f"outputs/kestrel/ccnu/direct{first}")
    boards = ("valley", "forward", "open")
    paths = dict(control="extend64201/batch2048/step3487744.pt",
                 tether="tether64501/batch2048/step3487744.pt",
                 anchor="extend64201/batch2048/step3364864.pt")
    assert len(list(root.glob("*.json"))) == 144
    for left, right in (("tether","anchor"), ("tether","control"), ("control","anchor")):
        rows = []
        for s, b, p in product(range(first, first+8), boards, (1, 2)):
            g = json.loads((root / f"{b}-{s}-{p}-{left}-{right}.json").read_text())
            assert (g["seed"],g["board"],g["seat"],g["model"],g["ref"]) == (s,b,p,left,right)
            assert g["paths"] == paths and max(g["moves"]) <= 16384
            assert g["rngs"] == {k:s*100+boards.index(b)*10+((i+s)%3 if first==64801 else i) for i,k in enumerate(paths)}
            rows.append(g)
        print(left,right,Counter(g["reason"] for g in rows))
        for cap in (4096,8192,16384):
            print(cap,Counter(g["result"] if max(g["moves"])<=cap else "open" for g in rows))
        print(200, Counter(g["result"] if g["round"]<=200 else "open" for g in rows))
        print("wins", *(Counter(g[key] for g in rows if g["result"]=="win") for key in ("board","seat")))
        print("pairs",Counter((a["result"],b["result"]) for a,b in zip(rows[::2],rows[1::2])))
        print("net by seed", [sum((g["result"]=="win")-(g["result"]=="loss") for g in rows[j:j+6])
                              for j in range(0,48,6)])
        late = [g for g in rows if max(g["moves"])>4096]
        for outcome in sorted({g["result"] for g in late}):
            group = [g for g in late if g["result"]==outcome]
            frames = [max((t for t in g["trace"] if max(t["moves"])<=4096),key=lambda t:sum(t["moves"])) for g in group]
            print("late", outcome,len(group),median(g["round"] for g in group),
                  *(median(t[k][0]-t[k][1] for t in frames) for k in ("units","hp")))


if __name__ == "__main__":
    review()
