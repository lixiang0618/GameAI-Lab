"""Paired seat gaps for valley vs 3241984, separately by checkpoint."""
import json
from pathlib import Path
import numpy as np

ROOT = Path("outputs/kestrel/ccnu")


def read(first):
    folder = ROOT/f"test{first}"
    old = first == 106501
    key = "game" if old else "valley" if first == 106101 else "old"
    pairs = []
    for seed in range(first, first + (32 if old else 64)):
        pair = []
        for seat in (1, 2):
            suffix = "-old" if old else ""
            game = json.loads((folder/f"{seed}{suffix}-{seat}.json").read_text())[key]
            assert (game["seed"],game["seat"]) == (seed, seat)
            pair.append(game)
        pairs.append(pair)
    return pairs


def summarize(tag, pairs):
    print(tag, len(pairs))
    for mark in ("256", "512", "1024"):
        def features(game):
            m = game["marks"][mark]
            return [m[k][0]-m[k][1] for k in ("hp","units")] + [m["rounds"], int(game["result"]=="win")]
        x = np.array([[features(g) for g in pair] for pair in pairs])
        d = x[:,0]-x[:,1]
        draws = np.random.default_rng(353).multinomial(len(x), [1/len(x)]*len(x), 10000)
        print(mark, "P1-P2", d.mean(0).round(3), "HP CI",
              np.quantile(draws@d[:,0]/len(x),[.025,.975]).round(2),
              "wins",x[:,:,3].sum(0), "wins without HP lead", ((x[:,:,0]<=0)*x[:,:,3]).sum(0))


if __name__ == "__main__":
    groups = [read(i) for i in (104701,106101)]
    for tag, group in zip((104701,106101), groups):
        summarize(tag,group)
    summarize("3323904",sum(groups,[]))
    summarize("credit78601",read(106501))
