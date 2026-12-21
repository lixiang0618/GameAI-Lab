"""Aggregate two complete evaluation blocks within each training seed."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from .terrain66101_review import review


def summarize(archive):
    root = Path("outputs/kestrel/ccnu")
    arm = {66101: "original", 66201: "repeat"}[archive]
    counts = Counter()
    for first, folder in ((66101, root/f"test{archive}"), (66401, root/"test66401"/arm)):
        with redirect_stdout(StringIO()):
            net = review(first, archive=archive)
        print(arm, first, "paired net", net)
        for p in folder.glob("*.json"):
            g = json.loads(p.read_text())
            assert g["stop"] is None and g["result"] in ("win", "loss", "draw")
            counts[g["model"], g["board"], g["seat"]] += int(g["result"] == "win")
    for model in ("control", "terrain"):
        print(arm, model, "wins", sum(n for k,n in counts.items() if k[0] == model))
        for board in ("valley", "forward", "open"):
            print(board, [counts[model, board, s] for s in (1,2)])


if __name__ == "__main__":
    for archive in (66101, 66201):
        summarize(archive)
