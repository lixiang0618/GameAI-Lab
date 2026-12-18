"""Sparse PPO with fresh, reachable HQ defense starts versus ordinary starts."""
import hashlib
import json
import os
import torch
from . import train
from .compare import ROOT, audit, copy_once, validate
from .defense_trial import Pressure
from .train import VALLEY

START = 6492
END = 6572
SOURCE = ROOT / "defense6412" / "control_v1"
PIN = "b46f06dd00a2e4aa115d0235f9f412c5f529d9534235b7e8cc526be9c60fd810"


def invaded(g, seat):
    return any(u.player != seat and (tile := g.grid.get_tile(u.x, u.y)).type == "h"
               and tile.player == seat for u in g.units)


def prefix(policy, seed, seat, limit=256):
    g, enemy = train.setup(seed, seat, "K", VALLEY)
    train.respond(g, seat, enemy)
    for step in range(limit):
        if g.game_over:
            break
        if invaded(g, seat):
            return (g, enemy), step
        policy.act(g)
        train.respond(g, seat, enemy)
    return None, step + 1


class Threat(Pressure):
    def __init__(self, root, template, champion):
        super().__init__(root, template, champion)
        self.source = self.load(self.root / "step3323904.pt")

    def choose(self, rng):
        name, snapshot, group = super().choose(rng)
        return name, snapshot, "hq_start" if name == "K" else group

    def start_threat(self, seed, seat):
        attempts = []
        state = None
        # Prefix samples are never part of the PPO batch or the policy RNG stream.
        with torch.random.fork_rng(devices=[]):
            for i in range(6):
                train.check()
                trial = seed + 1000000 * i
                torch.random.default_generator.manual_seed(trial)
                state, steps = prefix(self.source, trial, seat)
                attempts.append((trial, steps))
                if state is not None:
                    break
        with (self.root/"starts.jsonl").open("a") as f:
            print(json.dumps(dict(seat=seat, attempts=attempts, hit=state is not None)), file=f)
        return state if state is not None else train.setup(seed, seat, "K", VALLEY)


def run(tempo=False, credit=False):
    if tempo and credit:
        raise ValueError("Change only one factor")
    lam = .999 if credit else .995
    seed = SOURCE / "step3323904.pt"
    if not torch.cuda.is_available() or hashlib.sha256(seed.read_bytes()).hexdigest() != PIN:
        raise ValueError("Require CUDA and verified checkpoint")
    base = ROOT / ("credit6492" if credit else "tempo6492" if tempo else "threat6492")
    base.mkdir(exist_ok=False)
    os.environ["KESTREL_ANCHOR"] = "step3241984.pt"
    arms = (("ordinary", Pressure),) if tempo or credit else (("ordinary", Pressure), ("threat", Threat))
    for label, factory in arms:
        mode = "tempo_v1" if tempo else "control_v1"
        train.OUT = dest = base / label / mode
        dest.mkdir(parents=True)
        for name in ("step1815552.pt", "step3241984.pt", seed.name):
            copy_once(SOURCE/name, dest/name)
        if tempo:
            ck = torch.load(seed, map_location="cpu", weights_only=True)
            if ck["update"] != START or ck["shaping_id"] != "control_v1":
                raise ValueError("Unexpected tempo fork")
            with (dest/"latest.pt").open("xb") as f:
                torch.save(dict(ck, shaping_id=mode), f)
        else:
            copy_once(seed, dest/"latest.pt")
        print("START", label, flush=True)
        train.run(END-START, 512, lam=lam, long_duels=True, device="cuda",
                  save_every=4, champion="step1815552.pt", league_factory=factory)
        rows = list(map(json.loads, (dest/"metrics.jsonl").read_text().splitlines()))
        validate(rows, mode, START+1, END)
        if any(row["gae_lambda"] != lam for row in rows):
            raise ValueError("Unexpected GAE lambda")
        manifest = audit(dest, rows[-1]["archive"].split("/")[1], START+1, END)
        copy_once(dest/"latest.pt", dest/f"step{END*512}.pt")
        with (dest/f"audit{END}.json").open("x") as f:
            json.dump(manifest, f)
        print("VERIFIED", label, len(manifest), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tempo", action="store_true")
    group.add_argument("--credit", action="store_true")
    run(**vars(parser.parse_args()))
