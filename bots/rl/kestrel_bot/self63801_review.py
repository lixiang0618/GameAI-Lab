"""Convert both RNG assignments to player-one perspective."""
from collections import Counter
from itertools import product
from statistics import median
from pathlib import Path
import json


def review(folder="seat63801"):
    root = Path("outputs/kestrel/ccnu") / folder
    boards = ("valley", "forward", "open")
    assert len(list(root.glob("*.json"))) == 96
    for r, path in enumerate(("streams6492/batch2048/step3364864.pt", "control_v1/step3241984.pt"), 1):
        rows = []
        for b, s, seat in product(boards, range(63801, 63809), (1, 2)):
            g = json.loads((root / f"{b}-{s}-{seat}-{r}.json").read_text())
            assert (g["board"], g["seed"], g["seat"], g["replicate"]) == (b, s, seat, r)
            assert g["base"] == s*100 + boards.index(b)*10 and g["checkpoint"] == path
            assert max(g["moves"]) <= 16384 and g["round"] == g["position"]["rounds"] + 1
            if seat == 2:
                g["result"] = {"win": "loss", "loss": "win"}.get(g["result"], g["result"])
                g["hq_turns"], g["other_hq"] = g["other_hq"], g["hq_turns"]
                for frame in [*g["trace"], g["position"]]:
                    for key in ("units", "hp"):
                        frame[key].reverse()
            rows.append(g)
        print(path, "HQ", *(sum(bool(g[k]) for g in rows) for k in ("hq_turns", "other_hq")),
              Counter(g["reason"] for g in rows))
        for cap in (4096, 8192, 16384):
            print(cap, Counter(g["result"] if max(g["moves"]) <= cap else "open" for g in rows))
        print(200, Counter(g["result"] if g["round"] <= 200 else "open" for g in rows))
        print(Counter(g["board"] for g in rows if g["result"] == "win"))
        print(Counter((a["result"], b["result"]) for a, b in zip(rows[::2], rows[1::2])))
        late = [g for g in rows if max(g["moves"]) > 4096]
        frames = [max((t for t in g["trace"] if max(t["moves"]) <= 4096),
                      key=lambda t: sum(t["moves"])) for g in late]
        if late:
            print("late", Counter(g["result"] for g in late), median(g["round"] for g in late),
                  *(median(t[k][0]-t[k][1] for t in frames) for k in ("units", "hp")))


if __name__ == "__main__":
    review()
