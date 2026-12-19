"""Check the full paired orientation trial including games ending before the switch."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median


def review(first,board):
    rows = []
    for arm in ("streams6492","mixed6492"):
        root = Path("outputs/kestrel/ccnu")/f"orientation{first}"/arm
        expected = set(product(("AdvancedBot","MasterBot"),range(first,first+4),(1,2)))
        for path in root.glob("*.json"):
            r = json.loads(path.read_bytes())
            n,l = r["native"],r["late"]
            if (r["checkpoint"] != f"{arm}/batch2048/step3364864.pt" or r["board"] != board
                    or (l is None) != (n["decisions"]<=4096)
                    or (l and (n["prefix_sha"]!=l["prefix_sha"] or
                        n["potential_samples"][:33]!=l["potential_samples"][:33]))):
                raise ValueError(path)
            keys = set()
            for g in (n,l or n,r["early"]):
                keys.add((g["opponent"],g["seed"],g["seat"]))
                if not 0<g["decisions"]<=8192 or (g["result"]=="open" and g["decisions"]!=8192):
                    raise ValueError(path)
            key, = keys
            expected.remove(key)
            rows.append(r)
        if expected:
            raise ValueError(expected)
    for mode in ("native","late","early"):
        games = [r[mode] or r["native"] for r in rows]
        print(board,mode,Counter((g["opponent"],g["result"]) for g in games),
              "wins by 4096",sum(g["decisions"]<=4096 and g["result"]=="win" for g in games),
              "median",median(g["decisions"] for g in games),
              "over200",sum(g["position"]["rounds"]>200 for g in games))
    print(Counter((r["native"]["result"],r["early"]["result"]) for r in rows))


if __name__ == "__main__":
    review(61401,"mirror")
    review(61501,"rotate")
