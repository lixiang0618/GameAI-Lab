"""Compare four trained branches with their shared parent on identical games."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import json
from cap79201_review import paths, TRIALS, BOARDS


def review(root):
    parent = "defense6412/control_v1/step3323904.pt"
    models = [k for t in TRIALS for k in paths(t)]
    rows = []
    for n in (79201,79301,79501):
        assert "TEST_COMPLETE" in (root/f"test{n}.log").read_text()
    assert len(list((root/"test79501").glob("*.json"))) == 192
    for first in (79201,79301):
        for i,b,s in product(range(first,first+16), BOARDS, (1,2)):
            file = f"{i}-old-{b}-{s}.json"
            a,z = [json.loads((root/f"test{n}"/file).read_text()) for n in (79501,first)]
            assert a["parent"]==parent and set(z["games"])==set(models)
            assert a["reference"]==z["reference"]=="control_v1/step3241984.pt"
            assert a["board"]==z["board"]==b and z["opponent"]=="old"
            games = {parent:a["game"], **z["games"]}
            for g in games.values():
                assert (g["seed"],g["seat"])==(i,s) and max(g["moves"])<=16384
                assert (g["result"]=="open")==(g["stop"]=="decisions")
            rows.append((i,b,s,games))
    for k in [parent,*models]:
        diff, split, counts = Counter(), Counter(), Counter()
        for i,b,s,games in rows:
            g = games[k]
            counts[g["result"]] += 1
            for cap in (4096,8192):
                counts[cap] += max(g["moves"])>cap or g["result"]=="open"
            counts["over200"] += g["round"]>200
            d = int(g["result"]=="win")-int(games[parent]["result"]=="win")
            diff[i] += d
            split[s] += d
            split[b] += d
        rng = Random(79501)
        boot = sorted(sum(rng.choices(list(diff.values()), k=32)) for _ in range(5000))
        print(k,counts, sum(diff.values()),boot[125],boot[4875],dict(split))


if __name__=="__main__":
    review(Path("outputs/kestrel/ccnu"))
