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
                    if first>=80101 and c["moves"]:
                        for key in ("policy_sum","uniform_sum","top_closer"):
                            assert key in c and 0<=c[key]<=c["available"]+1e-3
                    if first>=80201:
                        for field, total in (("moves","moves"),("uniform","uniform_sum"),("policy","policy_sum"),("actual","progress")):
                            assert abs(c["near_"+field]+c["far_"+field]-c[total])<1e-5
                    if first>=80301:
                        assert 0<=c["samples"]<=c["far_moves"]
                        assert all(0<=c[x]<=c["samples"]+1e-4 for x in ("tv","masked","original","baseline"))
                        assert abs(c["original"]-c["masked"])<=c["tv"]+1e-3
                    if first==80401:
                        assert 0<=c["mixed_options"]<=c["samples"]
                        assert abs(c["positive_mass"]-c["negative_mass"]-c["original"]+c["masked"])<1e-5
                        assert c["positive_mass"]+c["negative_mass"]<=c["tv"]+1e-3
                    if first>=80001:
                        assert c["available"]==c["progress"]+c["missed"]
                        assert c["forced_nonprogress"]+c["available"]==c["moves"]<=c["options"]
                    if c["actions"]:
                        groups[phase,late].update(c)
        print(board,outcomes)
        for key,c in sorted(groups.items()):
            if first>=80201:
                for label in ("near","far"):
                    n = c[label+"_moves"]
                    if n:
                        print(key,label,n,"uniform/policy/actual %",*[round(100*c[label+"_"+f]/n,2)
                                for f in ("uniform","policy","actual")])
            if first>=80301 and c["samples"]:
                print(key,"far samples",c["samples"],"uniform/original/masked/TV %",
                      *[round(100*c[x]/c["samples"],4) for x in ("baseline","original","masked","tv")])
            if first==80401 and c["samples"]:
                print(key,"signed/absolute pp, mixed options %, expected cells",
                      round(100*(c["positive_mass"]-c["negative_mass"])/c["samples"],3),
                      round(100*(c["positive_mass"]+c["negative_mass"])/c["samples"],3),
                      round(100*c["mixed_options"]/c["samples"],2),round(c["gain_change"]/c["samples"],4))
            if first>=80101:
                print("uniform/policy/top/actual %",*[round(100*c[k]/c["moves"],2)
                      for k in ("uniform_sum","policy_sum","top_closer","progress")])
            print(key,c, "progress %",round(100*c["progress"]/c["moves"],2))


if __name__=="__main__":
    import sys
    review(Path("outputs/kestrel/ccnu")/("test80401" if "--paired" in sys.argv else "test80301" if "--masked" in sys.argv else "test80201" if "--visibility" in sys.argv else "test80101" if "--policy" in sys.argv else "test80001" if "--choices" in sys.argv else "test79901"))
