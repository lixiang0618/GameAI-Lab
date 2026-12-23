"""Paired 20-update pilot. Run arms in separate processes, sequentially."""
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from time import perf_counter

import torch
from . import speed_trial as streams, train, warning_prefix
from .duel import load

SOURCE = "mixk70001/batch2048/step3569664.pt"
PIN = "e8960720a4f19d4ee17fb6a34c07224127792e2ad8d8282e47a4ee2c85ee287c"


class Lane(streams.Lane):
    def choose(self, rng):
        name, enemy, group = super().choose(rng)
        if name == "K":
            self.k += 1
            if self.k % 2 == 1 and self.arm == "warning":
                group = "hq_start"
        return name, enemy, group

    def start_threat(self, seed, seat):
        start = perf_counter()
        state, (steps, turn, distance) = warning_prefix.sample(self.frozen, seed, seat)
        self.events.append(dict(seed=seed, seat=seat, steps=steps, turn=turn,
                                distance=distance, seconds=perf_counter()-start))
        return state


def init(index, arm):
    streams.init()
    lane = Lane()
    lane.enemy = streams.lane.enemy
    lane.activate(index)
    lane.pool.append(None)
    lane.cursor = (4 + index) % 5
    lane.k, lane.arm, lane.events = 0, arm, []
    lane.frozen, _ = load(SOURCE)
    streams.lane = lane


def collect(index, block, weights, horizon=512, offset=0):
    streams.lane.events.clear()
    payload = streams.sample(index, block, weights, seed_offset=300000+offset, horizon=horizon)
    return payload, list(streams.lane.events)


def run(arm, trial=72801):
    offset = {72801: 0, 73101: 100000}[trial]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = train.OUT / SOURCE
    assert hashlib.sha256(source.read_bytes()).hexdigest() == PIN
    net, steps = load(SOURCE)
    if arm == "smoke":
        for mode in ("ordinary", "warning"):
            init(0, mode)
            payload, events = collect(0, 0, pickle.dumps(net.state_dict()), 16, offset)
            batch, _ = streams.unpack([payload])
            assert len(batch[0]) == 16 and len(events) == int(mode == "warning")
            print(mode, events, pickle.loads(payload)[1]["version"])
        return
    if arm not in ("ordinary", "warning") or not torch.cuda.is_available():
        raise ValueError(arm)
    net.train().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    opt.load_state_dict(torch.load(source, map_location="cpu", weights_only=True)["optimizer"])
    dest = train.OUT / (f"warn{trial}_" + arm)
    archive = dest / "league"
    dest.mkdir(exist_ok=False)
    archive.mkdir()
    hashes = {}
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(1, initializer=init,
                   initargs=(i, arm), mp_context=mp.get_context("spawn"))) for i in range(4)]
        for block in range(20):
            train.check()
            start = perf_counter()
            weights = pickle.dumps({k:v.cpu() for k,v in net.state_dict().items()})
            jobs = [w.submit(collect, i, block, weights, offset=offset) for i,w in enumerate(workers)]
            payloads, events = zip(*(j.result() for j in jobs))
            batch, digest = streams.unpack(payloads)
            stats = [pickle.loads(p)[1] for p in payloads]
            assert len(batch[0]) == 2048
            assert all(r["reward_nonzero"] == len(r["completed"]) for r in stats)
            mid = perf_counter()
            torch.manual_seed(371300 + offset + block)
            loss = train.optimize(net, opt, batch)
            assert math.isfinite(loss)
            steps += 2048
            snap = dict(model={k:v.cpu() for k,v in net.state_dict().items()},
                        steps=steps, rev=train.REV, count_power=0.)
            path = archive / f"step{steps}.pt"
            torch.save(snap, path)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            full = dict(snap, optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                        arm=arm, trial=trial, block=block, source=PIN, shaping_id="control_v1")
            torch.save(full, dest/"latest.tmp")
            os.replace(dest/"latest.tmp", dest/"latest.pt")
            row = dict(steps=steps, block=block, lanes=stats, prefixes=events, loss=loss,
                       sample_s=mid-start, device=str(next(net.parameters()).device), digest=digest)
            with (dest/"metrics.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            print(arm, steps, row["device"], loss, events, flush=True)
    assert all(hashlib.sha256((archive/k).read_bytes()).hexdigest()==v for k,v in hashes.items())
    (dest/f"step{steps}.pt").write_bytes((dest/"latest.pt").read_bytes())
    (dest/"audit.json").write_text(json.dumps(hashes))
    print("VERIFIED", arm, steps)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 72801)
