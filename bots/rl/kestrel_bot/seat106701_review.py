"""Subtract same-policy seat effects using matched engine seeds."""
from seat106501_hp import ROOT, read, np, json


def hp(m):
    return m["hp"][0] - m["hp"][1]


def contrast(pair, same, mark):
    a, b = [hp(same[k]["marks"][mark]) for k in ("3323904", "3241984")]
    first, second = [hp(g["marks"][mark]) for g in pair]
    return [a, b, first-second, first-second-a-b]


if __name__ == "__main__":
    folder = ROOT/"test106701"
    pairs = read(104701) + read(106101)
    assert len(list(folder.glob("*.json"))) == len(pairs) == 128
    draws = np.random.default_rng(354).multinomial(128, [1/128]*128, 10000)
    for mark in ("256","512","1024"):
        rows = []
        for pair in pairs:
            seed = pair[0]["seed"]
            same = json.loads((folder/f"{seed}.json").read_text())
            rows.append(contrast(pair,same,mark))
        x = np.array(rows)
        print(mark, "self-new self-old cross residual", x.mean(0), np.quantile(draws@x/128,[.025,.975],axis=0))
        for batch, block in zip((104701,106101),np.split(x,2)):
            print(batch, mark, "mean", block.mean(0), "residual median", np.median(block[:,3]))
