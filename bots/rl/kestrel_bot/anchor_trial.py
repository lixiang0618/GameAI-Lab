"""Warm-start sparse PPO from the pinned league policy in an isolated directory."""
import hashlib
import json
import os
import torch
from . import KestrelBot, train
from .compare import ROOT, copy_once, validate, audit

SOURCE = ROOT / "control_v1"
DEST = ROOT / "anchor_v1" / "control_v1"
PIN = "779563f86e72e262f28157cf5b21433ed345584d6e76a56e106405c7323c8dde"
START, END = 6332, 6412


def run():
    seed = SOURCE / "step3241984.pt"
    if not torch.cuda.is_available() or hashlib.sha256(seed.read_bytes()).hexdigest() != PIN:
        raise ValueError("Require CUDA and original anchor")
    ck = torch.load(seed, map_location="cpu", weights_only=True)
    if (ck["update"], ck["steps"], ck["rev"]) != (START, START*512, train.REV):
        raise ValueError("Unexpected snapshot")
    torch.manual_seed(51541)
    model = KestrelBot()
    model.load_state_dict(ck["model"])
    # League snapshots contain no Adam moments. Keep the original file immutable.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    DEST.mkdir(parents=True, exist_ok=False)
    for name in ("step1815552.pt", "step3241984.pt"):
        copy_once(SOURCE/name, DEST/name)
    with (DEST/"latest.pt").open("xb") as f:
        torch.save(dict(**ck, optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                        frozen=None, shaping_id="control_v1"), f)
    train.OUT = DEST
    os.environ["KESTREL_STRATIFIED"] = "1"
    os.environ["KESTREL_ANCHOR"] = seed.name
    train.run(END-START, 512, lam=.995, long_duels=True, device="cuda",
              save_every=4, champion="step1815552.pt")
    rows = list(map(json.loads, (DEST/"metrics.jsonl").read_text().splitlines()))
    validate(rows, "control_v1", START+1, END)
    manifest = audit(DEST, rows[-1]["archive"].split("/")[1], START+1, END)
    copy_once(DEST/"latest.pt", DEST/f"step{END*512}.pt")
    with (DEST/f"audit{END}.json").open("x") as f:
        json.dump(manifest, f)
    print("VERIFIED anchor_v1", len(manifest), flush=True)


if __name__ == "__main__":
    run()
