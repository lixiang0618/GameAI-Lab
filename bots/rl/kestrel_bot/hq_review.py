"""Compare occupied-HQ responses with the archived base games."""
from pathlib import Path
import json
from .knight_review import review


def audit():
    review(63201)
    root = Path("outputs/kestrel/ccnu")
    paths = list((root / "hq63201").glob("*.json"))
    if len(paths) != 96:
        raise ValueError(len(paths))
    for path in sorted(paths):
        g = json.loads(path.read_text())
        old = json.loads((root / "knight63201" / path.name).read_text())
        if not g["verified"] or any(g[k] != v for k, v in old.items() if k != "seconds"):
            raise ValueError(path)
        turns = list(g["hq_turns"].values())
        if turns:
            print(path.name, g["result"], g["reason"], len(turns),
                  sum(t["offered"] > 0 for t in turns),
                  sum(t["offered"] for t in turns), sum(t["attacks"] for t in turns))


if __name__ == "__main__":
    audit()
