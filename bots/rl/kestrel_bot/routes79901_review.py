from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import json


def review(root):
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
    assert len(list(root.glob("*.json")))==64
    first = int(root.name[4:])
    for board in ("valley","open"):
        outcomes = Counter()
        groups = defaultdict(Counter)
        for i,s in product(range(first,first+16),(1,2)):
            r = json.loads((root/f"{i}-{board}-{s}.json").read_text())
            assert r["board"]==board and len(r["games"])==2
            for trial in (78301,78601):
                g = r["games"][f"cap79101/{trial}/step3569664.pt"]
                assert (g["seed"],g["seat"],g["opponent"])==(i,s,"K")
                late = g["decisions"]>4096
                outcomes[late,g["result"]] += 1
                for phase,stats in enumerate(g["route"]):
                    c = Counter(stats)
                    assert c["actions"]==max(0,min(2048 if phase<2 else 16384,g["decisions"]-2048*phase))
                    assert c["detour"]<=c["progress"]<=c["moves"]<=c["actions"]
                    assert board!="open" or c["detour"]+c["false_progress"]==0
                    if first==80101 and c["moves"]:
                        for key in ("policy_sum","uniform_sum","top_closer"):
                            assert key in c and 0<=c[key]<=c["available"]+1e-3
                    if first>=80001:
                        assert c["available"]==c["progress"]+c["missed"]
                        assert c["forced_nonprogress"]+c["available"]==c["moves"]<=c["options"]
                    if c["actions"]:
                        groups[phase,late].update(c)
        print(board,outcomes)
        for key,c in sorted(groups.items()):
            if first==80101:
                print("uniform/policy/top/actual %",*[round(100*c[k]/c["moves"],2)
                      for k in ("uniform_sum","policy_sum","top_closer","progress")])
            print(key,c, "progress %",round(100*c["progress"]/c["moves"],2))


if __name__=="__main__":
    import sys
    review(Path("outputs/kestrel/ccnu")/("test80101" if "--policy" in sys.argv else "test80001" if "--choices" in sys.argv else "test79901"))
