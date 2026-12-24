"""Four matched policy combinations, recorded from seat one."""
from collections import Counter
from pathlib import Path
from itertools import product
import random
import json

root = Path("outputs/kestrel/ccnu")
ref = "control_v1/step3241984.pt"
mix = "mixk70001/batch2048/step3569664.pt"
for batch,n in ((77201,192),(77301,96)):
    assert "TEST_COMPLETE" in (root/f"test{batch}.log").read_text()
    assert len(list((root/f"test{batch}").glob("*.json")))==n
seeds = range(77201,77225)
for board in ("forward","forward_open"):
    wins = {}
    for i,cell in product(seeds,("rr","mr","rm","mm")):
        batch,tag,seat,path,opp = {
            "rr":(77301,"ref",1,ref,ref),"mm":(77301,"mix",1,mix,mix),
            "mr":(77201,"1",1,mix,ref),"rm":(77201,"2",2,mix,ref)}[cell]
        g = json.loads((root/f"test{batch}/{i}-{board}-{tag}.json").read_text())
        assert (g["seed"],g["board"],g["seat"],g["path"],g["reference"])==(i,board,seat,path,opp)
        assert g["result"] in ("win","loss")
        wins[i,cell] = int((g["result"]=="win")== (seat==1))
    print(board,{c:sum(wins[i,c] for i in seeds) for c in ("rr","mr","rm","mm")})
    for a,b in (("mr","rr"),("mm","rm"),("rr","rm"),("mr","mm")):
        delta = [wins[i,a]-wins[i,b] for i in seeds]
        rng = random.Random(77301)
        boot = sorted(sum(rng.choices(delta,k=24)) for _ in range(5000))
        print(a,b,Counter(delta),sum(delta),boot[125],boot[4875])
    gap = [(wins[i,"rr"]+wins[i,"mm"]-wins[i,"mr"]-wins[i,"rm"])/2 for i in seeds]
    rng = random.Random(77301)
    boot = sorted(sum(rng.choices(gap,k=24))/24 for _ in range(5000))
    print("self minus cross",sum(gap)/24,boot[125],boot[4875])
