from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys

first = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv)>1 else 71101
assert first in (71101,71201,71301)
board = "open" if first == 71301 else "valley"
opponents = ("old", "champion") if first == 71101 else ("old",)
seeds = range(first, first + 32 // len(opponents))

root = Path(f"outputs/kestrel/ccnu/test{first}")
assert len(list(root.glob("*.json"))) == 128
for opp in opponents:
    pairs = []
    for seed, seat in product(seeds, (1,2)):
        pair = []
        for t in (1.,0.85):
            g = json.loads((root / f"{seed}-{seat}-{opp}-{t}.json").read_text())
            assert (g["seed"],g["seat"],g["opponent"],g["temperature"],g["board"]) == (seed,seat,opp,t,board)
            assert g["steps"] == g["moves"][seat-1]
            pair.append(g)
        a,b = pair
        if min(a["steps"],b["steps"]) <= 2048:
            assert a["digest"] == b["digest"]
        pairs.append(pair)
    for games in zip(*pairs):
        print(opp, games[0]["temperature"])
        for limit in (4096,8192,200,None):
            print(limit,Counter("open" if limit and (g["round"] if limit==200 else max(g["moves"]))>limit else g["result"] for g in games))
        print(Counter((g["seat"],g["reason"]) for g in games if g["result"]=="loss"))
    print(Counter((a["result"],b["result"]) for a,b in pairs))
