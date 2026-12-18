"""Matched historical self-play and PFSP pilots. A is the archived Pressure control."""
from collections import defaultdict
import hashlib
import json
import os
import torch
from . import train
from .league import League
from .compare import ROOT, audit, copy_once, validate
from .threat_trial import START, END, SOURCE, PIN

BASE = ROOT / "pool6492"
CONTROL = ROOT / "threat6492/ordinary/control_v1"


class Historical(League):
    adaptive = False

    def __init__(self, root, template, champion):
        super().__init__(root, template, champion)
        self.origin = self.load(self.root / "step3323904.pt")
        self.scores = defaultdict(list)

    def observe(self, games):
        for game in games:
            if game["result"] != "open":
                self.scores[game["version"]].append(
                    {"win": 1., "draw": .5, "loss": 0.}[game["result"]])

    def weight(self, version):
        if not self.adaptive:
            return 1.
        outcomes = self.scores[version]
        p = (1 + sum(outcomes)) / (2 + len(outcomes))
        return .05 + (1 - p)**2

    def choose(self, rng):
        pool = {model.version: (label, model) for label, model in (
            ("champion", self.champion), ("anchor", self.anchor),
            ("origin", self.origin), ("recent", self.recent))}
        weights = [self.weight(v) for v in pool]
        version = rng.choices(list(pool), weights=weights)[0]
        self.starts += 1
        with (self.root / "choices.jsonl").open("a") as out:
            print(json.dumps(dict(game=self.starts, chosen=version,
                  probabilities={v: w/sum(weights) for v, w in zip(pool, weights)})), file=out)
        label, model = pool[version]
        return "self", model, label


class PFSP(Historical):
    adaptive = True


def run(label):
    factory = {"uniform": Historical, "pfsp": PFSP}[label]
    seed = SOURCE / "step3323904.pt"
    if not torch.cuda.is_available() or hashlib.sha256(seed.read_bytes()).hexdigest() != PIN:
        raise ValueError("Require CUDA and pinned origin")
    rows = list(map(json.loads, (CONTROL / "metrics.jsonl").read_text().splitlines()))
    validate(rows, "control_v1", START+1, END)
    if not (CONTROL / "step3364864.pt").exists() or any(r["gae_lambda"] != .995 for r in rows):
        raise ValueError("Invalid control")
    os.environ["KESTREL_ANCHOR"] = "step3241984.pt"
    train.OUT = dest = BASE / label / "control_v1"
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("step1815552.pt", "step3241984.pt", seed.name):
        if (SOURCE/name).read_bytes() != (CONTROL/name).read_bytes():
            raise ValueError("Control inputs differ")
        copy_once(SOURCE/name, dest/name)
    copy_once(seed, dest/"latest.pt")
    print("START", label, flush=True)
    train.run(END-START, 512, lam=.995, long_duels=True, device="cuda",
              save_every=4, champion="step1815552.pt", league_factory=factory)
    rows = list(map(json.loads, (dest/"metrics.jsonl").read_text().splitlines()))
    validate(rows, "control_v1", START+1, END)
    if any(r["gae_lambda"] != .995 or r["group"] not in
           {"origin", "champion", "anchor", "recent"} for r in rows):
        raise ValueError("Unexpected training schedule")
    manifest = audit(dest, rows[-1]["archive"].split("/")[1], START+1, END)
    copy_once(dest/"latest.pt", dest/"step3364864.pt")
    with (dest/"audit6572.json").open("x") as f:
        json.dump(manifest, f)
    print("VERIFIED", label, len(manifest), flush=True)


if __name__ == "__main__":
    import sys
    run(sys.argv[1])
