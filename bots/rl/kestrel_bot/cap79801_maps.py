"""Matched valley/open diagnostics. Report speed only for paired victories."""
from collections import Counter
from pathlib import Path
from statistics import median
import json


def review(root):
    for name in ("AdvancedBot","MasterBot","K","B"):
        counts, steps, rounds = Counter(), [], []
        for batch in ((79801,) if name.endswith("Bot") else (79201,79301)):
            folder = root/f"test{batch}"
            assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text()
            for i in range(batch,batch+16):
                for s in (1,2):
                    pair = []
                    for board in ("valley","open"):
                        r = json.loads((folder/f"{i}-{name}-{board}-{s}.json").read_text())
                        assert r["board"]==board and r["opponent"]==name
                        pair.append(r["games"])
                    assert pair[0].keys()==pair[1].keys() and len(pair[0])==4
                    for k,a in pair[0].items():
                        b = pair[1][k]
                        assert all((g["seed"],g["seat"])==(i,s) for g in (a,b))
                        counts["pairs"] += 1
                        for board,g in zip(("valley","open"),(a,b)):
                            counts[board,"wins"] += g["result"]=="win"
                            if g["decisions"]>4096 or g["result"]=="open":
                                counts[board,"late"] += 1
                                counts[board,g["result"]] += 1
                                f = next(x for x in g["potential_samples"] if x["step"]==4096)
                                counts[board,"ahead"] += all(f[m][0]>f[m][1] for m in ("hp","units"))
                        if a["result"]==b["result"]=="win":
                            steps.append(a["decisions"]-b["decisions"])
                            rounds.append(a["round"]-b["round"])
        print(name, counts, "paired wins/median excess decisions/rounds",len(steps),median(steps),median(rounds))


if __name__=="__main__":
    review(Path("outputs/kestrel/ccnu"))
