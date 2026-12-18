"""Matched mixed-map PPO from 3282944. Only the HQ potential differs."""
import hashlib
import json
import os
import torch
from . import train
from .compare import ROOT, audit, copy_once, validate
from .league import League

SOURCE = ROOT / "anchor_v1" / "control_v1"
BASE = ROOT / "defense6412"
PIN = "b0e42b5a18adbbe30a5860b21e93f7e78c79cb5bd06605592898795d8369be97"
START, END = 6412, 6492


class Pressure(League):
    def choose(self, rng):
        slot = self.starts % 4
        self.starts += 1
        if slot in (0, 2):
            return "K", None, "baseline"
        if slot == 1:
            return "self", self.anchor, "anchor"
        return "self", self.recent, "recent"

    def observe(self, games):
        pass


def run(aligned=False):
    seed = SOURCE / "step3282944.pt"
    if not torch.cuda.is_available() or hashlib.sha256(seed.read_bytes()).hexdigest() != PIN:
        raise ValueError("Require CUDA and verified starting weights")
    ck = torch.load(seed, map_location="cpu", weights_only=True)
    if (ck["update"], ck["steps"], ck["shaping_id"]) != (START, START*512, "control_v1"):
        raise ValueError("Invalid seed")
    base = ROOT/"aligned6412" if aligned else BASE
    base.mkdir(parents=True, exist_ok=False)
    os.environ["KESTREL_ANCHOR"] = "step3241984.pt"
    arms = ("control_v1",) if aligned else ("control_v1", "hq_v1")
    for arm in arms:
        train.OUT = dest = base / arm
        dest.mkdir()
        for name in ("step1815552.pt", "step3241984.pt", seed.name):
            copy_once(SOURCE/name, dest/name)
        with (dest/"latest.pt").open("xb") as f:
            torch.save(dict(ck, shaping_id=arm, align_mirror=aligned), f)
        print("START", arm, flush=True)
        train.run(END-START, 512, lam=.995, long_duels=True, mix_maps=True, device="cuda",
                  save_every=4, champion="step1815552.pt", league_factory=Pressure,
                  align_mirror=aligned)
        rows = list(map(json.loads, (dest/"metrics.jsonl").read_text().splitlines()))
        validate(rows, arm, START+1, END)
        if any(row["align_mirror"] != aligned for row in rows):
            raise ValueError("Unexpected orientation")
        manifest = audit(dest, rows[-1]["archive"].split("/")[1], START+1, END)
        copy_once(dest/"latest.pt", dest/f"step{END*512}.pt")
        with (dest/f"audit{END}.json").open("x") as f:
            json.dump(manifest, f)
        print("VERIFIED", arm, len(manifest), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned", action="store_true")
    run(parser.parse_args().aligned)
