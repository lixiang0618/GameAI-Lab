"""Remote-only throughput trial. Four 512-step streams, one CUDA learner, no promotion."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
import pickle
import random
from time import perf_counter
import torch
from . import train
from .duel import load
from .potentials import Shaper

ROOT = "defense6412/control_v1/"
N = 4


ROTATION = ("step3241984.pt", "extend64201/batch2048/step3364864.pt",
            "extend64201/batch2048/step3487744.pt", "tether64501/batch2048/step3487744.pt")


class Lane:
    pool = None

    def activate(self, index):
        self.pool = [self.enemy]
        for path in ROTATION[1:]:
            net, _ = load(path)
            net.version = path
            self.pool.append(net)
        self.cursor = index

    def choose(self, rng):
        if self.pool is None:
            return "self", self.enemy, "anchor"
        enemy = self.pool[self.cursor]
        self.cursor = (self.cursor+1) % len(self.pool)
        if enemy is None:
            return "K", None, "script_k"
        return "self", enemy, "anchor"


def init(opponent="step3241984.pt"):
    global lane, policy, carry
    torch.set_num_threads(1)
    policy, _ = load(ROOT+"step3323904.pt")
    lane = Lane()
    lane.enemy, _ = load(ROOT+opponent)
    lane.enemy.version = opponent
    carry = {}


def sample(index, block, weights, fixed_seat=None, horizon=512, lam=.995, rotate=False, seed_offset=0, vary=False, late_k=False, gae_span=None, action_cap=8192, balance_anchor=False):
    opening = None
    if vary and block >= 80:
        if vary == "pair":
            from .pair_openings import opening
        elif vary == "rare_shift":
            from .shift_openings import rare_opening as opening
        elif vary == "shift":
            from .shift_openings import opening
        else:
            from .training_openings import opening
    if block == 0:
        carry.clear()
        if balance_anchor:
            from .seat106401 import SeatBudget
            lane.seat_budget = SeatBudget(index)
    if rotate and block == 20:
        lane.activate(index)
    if late_k and block == 80:
        lane.pool.append(None)  # K enters only at the next vacant rotation slot.
    seed = 810000 + seed_offset + block*N + index
    random.seed(seed)
    train.np.random.seed(seed)
    torch.manual_seed(seed)
    params = pickle.loads(weights)
    if "hq.weight" in params and not hasattr(policy,"hq"):
        policy.enable_hq()
    policy.load_state_dict(params)
    batch, stats = train.collect(policy, None, seed, horizon, carry, lam=lam,
        long_duels=True, league=lane, finish_reward_v1=True,
        shaper=Shaper("control_v1", None), fixed_seat=fixed_seat, opening=opening, gae_span=gae_span, action_cap=action_cap)
    states, *rest = batch
    boards, info, edges = zip(*states)
    # Pack contiguous buffers instead of transferring thousands of tensor handles.
    parts = [torch.stack(boards), torch.stack(info), torch.cat(edges),
             torch.tensor([len(e) for e in edges]), *rest]
    return pickle.dumps(([t.numpy() for t in parts], stats), protocol=5)


def unpack(payloads):
    states, rest = [], []
    digest = sha256()
    for payload in payloads:
        arrays, stats = pickle.loads(payload)
        digest.update(json.dumps(stats, sort_keys=True).encode())
        for a in arrays:
            digest.update(a.tobytes())
        boards, info, edges, sizes, *extra = map(torch.from_numpy, arrays)
        states.extend(zip(boards, info, edges.split(sizes.tolist())))
        rest.append(extra)
    return (states, *(torch.cat(x) for x in zip(*rest))), digest.hexdigest()


def trial(workers, parallel, blocks):
    net, _ = load(ROOT+"step3323904.pt")
    net.train().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    ck = torch.load(train.OUT/ROOT/"step3323904.pt", map_location="cpu", weights_only=True)
    opt.load_state_dict(ck["optimizer"])
    results = []
    for block in range(blocks):
        start = perf_counter()
        weights = pickle.dumps({k:v.cpu() for k,v in net.state_dict().items()})
        futures = []
        for i, worker in enumerate(workers):
            f = worker.submit(sample, i, block, weights)
            futures.append(f)
            if not parallel:
                f.result()
        batch, signature = unpack([f.result() for f in futures])
        mid = perf_counter()
        torch.manual_seed(71300+block)
        loss = train.optimize(net, opt, batch)
        torch.cuda.synchronize()
        end = perf_counter()
        row = dict(parallel=parallel, block=block, sample_s=mid-start, update_s=end-mid,
                   total_s=end-start, steps=len(batch[0]), loss=loss, digest=signature)
        print(json.dumps(row), flush=True)
        results.append(row)
    return results


def main():
    from contextlib import ExitStack
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    train.check()
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(1, initializer=init,
                   mp_context=mp.get_context("spawn"))) for _ in range(N)]
        for f in [w.submit(torch.get_num_threads) for w in workers]:
            assert f.result() == 1
        print("READY", torch.cuda.get_device_name(), flush=True)
        # Warm up both the simulator and the CUDA optimizer before timing.
        trial(workers, True, 1)
        a = trial(workers, False, 2)
        b = trial(workers, True, 2)
        for x,y in zip(a,b):
            if x["digest"] != y["digest"] or x["loss"] != y["loss"]:
                raise RuntimeError("Divergent trajectories or updates")
        print("VERIFIED", {k:sum(x[k] for x in a)/sum(x[k] for x in b)
                           for k in ("sample_s","total_s")}, flush=True)


if __name__ == "__main__":
    main()
