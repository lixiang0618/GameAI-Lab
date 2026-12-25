"""Matched HQ losses across both training seeds and GAE spans."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(root):
    for opponent in ("B", "K"):
        patterns = Counter()
        for seed, board, seat in product(range(78701, 78717), ("valley", "forward", "open"), (1, 2)):
            flags = []
            for test, trial in ((78801, 78301), (78701, 78601)):
                file = root / f"test{test}/{seed}-{opponent}-{board}-{seat}.json"
                data = json.loads(file.read_text())
                assert (data["opponent"], data["board"]) == (opponent, board)
                for span in (512, 1024):
                    g = data["games"][f"credit{trial}/span{span}/step3569664.pt"]
                    assert (g["seat"], g["seed"]) == (seat, seed)
                    flags.append(g["reason"] == "hq_capture" and g["result"] == "loss")
            patterns[tuple(flags)] += 1
        assert sum(patterns.values()) == 96
        totals = [sum(n for flags, n in patterns.items() if flags[j]) for j in range(4)]
        print(opponent, "HQ losses original then independent", totals,
              "all four", patterns[(True,)*4], "both 1024 only", patterns[(False,True)*2],
              "any", 96-patterns[(False,)*4])
        for j in (0, 2):
            print("new / avoided", *[sum(n for flags, n in patterns.items()
                                        if flags[j:j+2] == pair)
                                    for pair in ((False, True), (True, False))])


if __name__ == "__main__":
    review(Path("outputs/kestrel/ccnu"))
