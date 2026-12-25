"""Development-only estimate of unresolved games at the official action budget."""
from pathlib import Path
import json


def review(root, partial=False):
    for t in (78301,78601):
        for model in (f"credit{t}/span512",f"cap79101/{t}"):
            estimates = []
            for name in ("AdvancedBot","MasterBot","K","B"):
                batches = (79801,) if name.endswith("Bot") else (79201,79301)
                games = []
                for batch in batches:
                    folder = root/f"test{batch}"
                    if not partial:
                        assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text()
                    for seed in range(batch,batch+16):
                        files = [folder/f"{seed}-{name}-valley-{seat}.json" for seat in (1,2)]
                        if partial and not all(p.exists() for p in files):
                            break
                        for seat,p in enumerate(files,1):
                            r = json.loads(p.read_text())
                            g = r["games"][model+"/step3569664.pt"]
                            assert (r["board"],g["opponent"],g["seed"],g["seat"]) == ("valley",name,seed,seat)
                            games.append(g)
                n = sum(g["decisions"]>4096 or g["result"]=="open" for g in games)
                print(model, name, n, len(games))
                if games:
                    estimates.append(20*n/len(games))
            if not partial:
                print("projected open per 80", sum(estimates))


if __name__=="__main__":
    import sys
    partial = "--partial" in sys.argv
    review(Path("outputs/kestrel" if partial else "outputs/kestrel/ccnu"),partial)
