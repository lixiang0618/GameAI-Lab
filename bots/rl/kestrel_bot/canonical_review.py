"""Compare paired orientations without counting mirrored copies as independent wins."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(root, ordered, first=62101, variant="swap_"):
    pairs = []
    for arm, board, seed in product(("streams6492", "mixed6492"),
                                    ("valley", "forward", "open"), range(first, first + 4)):
        path = root / f"{arm}-{board}-{seed}.json"
        report = json.loads(path.read_text(encoding="utf8"))
        if report["checkpoint"] != f"{arm}/batch2048/step3364864.pt" or report.get("sort_edges", True) != ordered:
            raise ValueError(path)
        a, b = report["games"]
        for g, name in ((a, board), (b, variant + board)):
            if (g["board"], g["seed"], g["seat"]) != (name, seed, 1):
                raise ValueError(path)
            if len(g["hashes"]) != 2 or any(len(bytes.fromhex(h)) != 32 for h in g["hashes"]):
                raise ValueError(path)
            if not g["trace"] or max(g["moves"]) > 8192 or g["result"] not in ("open", "win", "loss"):
                raise ValueError(path)
            if g["result"] == "open":
                print(name, path.name, g["stop"], g["position"])
        pairs.append((a, b))
    if len(list(root.glob("*.json"))) != len(pairs):
        raise ValueError(root)
    for field in ("hashes", "trace", "position", "result", "moves", "reason"):
        print(field, sum(a[field] == b[field] for a, b in pairs))
    for games in zip(*pairs):
        print(Counter((g["result"], g["reason"]) for g in games))
        for label, cut in (("4096", lambda g: max(g["moves"]) > 4096),
                           ("200", lambda g: g["position"]["rounds"] >= 200)):
            print(label, Counter("pending" if cut(g) else g["result"] for g in games))


if __name__ == "__main__":
    base = Path("outputs/kestrel/ccnu")
    review(base / "canonical62101", True)
    if (base / "unsorted62101").exists():
        review(base / "unsorted62101", False)
    if (base / "quarter62201").exists():
        review(base / "quarter62201", True, 62201, "cw_")
