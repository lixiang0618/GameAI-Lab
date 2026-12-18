"""Isolated adaptive opponent experiment, starting from control update 6454."""
import argparse
from collections import defaultdict, deque
import json
import os

import torch
from . import train
from .audit import audit
from .compare import ROOT, copy_once, validate
from .league import League

START = 6454
ARM = "control_v1"
BASE = ROOT / ARM
OUT = ROOT / "adaptive_v1" / ARM
ANCHOR = "step3241984.pt"
CHAMPION = "step1815552.pt"


def weight(results):
    # Beta(1,1) smoothed failure rate. Unfinished games have half weight.
    return ((1 + sum({"loss": 1, "win": 0, "open": .5, "draw": .5}[r]
                     for r in results)) / (2 + len(results))) ** 2 + .04


class Adaptive(League):
    def __init__(self, root, template, champion):
        super().__init__(root, template, champion)
        self.results = defaultdict(lambda: deque(maxlen=12))
        # Seed only with games known at the fork. Never read future outcomes.
        for path, cutoff in [(BASE/"metrics.jsonl", START), (self.root/"metrics.jsonl", None)]:
            if path.exists():
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    if cutoff is None or row["update"] <= cutoff:
                        self.observe(row["completed"])

    def observe(self, games):
        for g in games:
            self.results[g["group"]].append(g["result"])

    def choose(self, rng):
        slot = self.starts % 10
        self.starts += 1
        group = ("anchor", "recent", None, "champion", None,
                 "baseline", "anchor", None, "history", "recovery")[slot]
        if group is None:
            options = ("anchor", "recent", "champion", "history")
            group = rng.choices(options, weights=[weight(self.results[k]) for k in options])[0]
        if group == "baseline":
            return rng.choice(("AdvancedBot", "K")), None, group
        if group == "recovery":
            return rng.choice(("RandomBot", "SimpleBot", "MediumBot")), None, group
        if group == "history":
            opponent = self.load(rng.choice(self.history[:-20] or self.history))
        else:
            opponent = getattr(self, group)
        return "self", opponent, group


def run(start, end):
    if not START <= start < end or not torch.cuda.is_available():
        raise ValueError("Invalid block or missing CUDA")
    OUT.mkdir(parents=True, exist_ok=True)
    if start == START:
        for name in (ANCHOR, CHAMPION, "step2921472.pt", f"step{START*512}.pt"):
            copy_once(BASE/name, OUT/name)
        copy_once(OUT/f"step{START*512}.pt", OUT/"latest.pt")
    elif not (OUT/f"audit{start}.json").is_file():
        raise ValueError("Missing previous audit")
    copy_once(OUT/"latest.pt", OUT/f"step{start*512}.pt")
    ck = torch.load(OUT/"latest.pt", map_location="cpu", weights_only=True)
    metrics = OUT/"metrics.jsonl"
    if (ck["update"] != start or ck["steps"] != start*512 or
            (metrics.exists() and json.loads(metrics.read_text().splitlines()[-1])["update"] != start)
            or any((OUT/"league").glob(f"*/step{(start+1)*512}.pt"))):
        raise ValueError("Inspect interrupted block before proceeding")
    train.OUT = OUT
    os.environ["KESTREL_ANCHOR"] = ANCHOR
    train.run(end-start, 512, lam=.995, long_duels=True, device="cuda",
              save_every=4, champion=CHAMPION, league_factory=Adaptive)
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    rows = [r for r in rows if r["update"] > start]
    validate(rows, ARM, start+1, end)
    manifest = audit(OUT, rows[-1]["archive"].split("/")[1], start+1, end)
    copy_once(OUT/"latest.pt", OUT/f"step{end*512}.pt")
    with (OUT/f"audit{end}.json").open("x") as f:
        json.dump(manifest, f)
    print("VERIFIED adaptive_v1", start, end, len(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    run(args.start, args.end)
