"""Match first-player policy and RNG stream, varying only the second policy."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

root = Path("outputs/kestrel/ccnu")
other = {"old":"mixk", "mixk":"old"}
for run in (71401,71601):
    assert len(list((root/f"test{run}").glob("*.json"))) == 128

def read(run, seed, board, first, seat):
    actor = first if seat == 1 or run == 71401 else other[first]
    g = json.loads((root/f"test{run}"/f"{seed}-{board}-{actor}-{seat}.json").read_text())
    assert (g["seed"],g["board"],g["model"],g["seat"]) == (seed,board,actor,seat)
    assert not g.get("swapped",False)
    if run == 71601:
        assert g["opponent"] == other[actor]
    res = g["result"] if seat == 1 else dict(win="loss",loss="win",open="open")[g["result"]]
    return tuple("open" if t and (g["round"] if t == 200 else max(g["moves"])) > t else res
                 for t in (4096,8192,200,None))

for board,first in product(("valley","open"),("mixk","old")):
    pairs = [(read(71401,*args),read(71601,*args)) for args in
             product(range(71401,71417),(board,),(first,),(1,2))]
    print(board,first,Counter((a[-1],b[-1]) for a,b in pairs))
    for group in zip(*pairs):
        print([tuple(col.count(k) for k in ("win","loss","open")) for col in zip(*group)])
