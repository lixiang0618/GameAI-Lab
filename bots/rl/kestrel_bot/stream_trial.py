"""Equal exposure, four persistent streams. Compare update after each vs all streams."""
import os
from copy import deepcopy
import json
import pickle
import math
import hashlib
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from time import perf_counter
import torch
from . import train
from .speed_trial import ROOT, init, sample, unpack, ROTATION
from .duel import load
from .threat_trial import PIN

START = 3323904


def run(width, mixed=False, balanced=False, long_segment=False, slow_decay=False, extended=False, tether=False, rotate=False, longer=False, late_lambda=False, reseed=False, vary=False, late_seats=False, late_entropy=False, late_lr=False, late_clip=False, late_adv=False, shift=False, rare_shift=False, late_anchor=False, seat_weight=False, late_k=False, pair=False, credit=None, independent_credit=False, action_cap=8192, balance_anchor=False, hq_context=False):
    if action_cap != 8192 and (action_cap != 12288 or credit != 512):
        raise ValueError('Invalid cap trial')
    if independent_credit and not credit:
        raise ValueError("Independent credit requires a span")
    if credit is not None and (credit not in (512,1024) or not late_k or pair or reseed):
        raise ValueError("Matched GAE requires original late K rotation")
    if pair and (seat_weight or late_anchor or reseed):
        raise ValueError("Pair requires original unweighted streams")
    if late_k and (seat_weight or late_anchor):
        raise ValueError("K rotation needs the original unweighted stream")
    if seat_weight and late_anchor:
        raise ValueError("Seat weights require the original anchor")
    if (pair or late_anchor or seat_weight or late_k) and (width != 4 or not longer or not rotate or any((mixed, balanced, long_segment, slow_decay, late_lambda, vary, late_seats, late_entropy, late_lr, late_clip, late_adv, shift, rare_shift))):
        raise ValueError("Late anchor requires the unmodified four-worker long rotation")
    if rare_shift:
        if shift:
            raise ValueError("Choose only one shift schedule")
        shift = True
    if shift:
        if vary or reseed or width != 4:
            raise ValueError("Shift requires the original four streams")
        vary = "rare_shift" if rare_shift else "shift"
    if late_adv and (not longer or vary or late_lambda or late_seats or late_entropy or late_lr or late_clip or reseed or width != 4):
        raise ValueError("Advantage trial requires four original long streams")
    if late_clip and (not longer or vary or late_lambda or late_seats or late_entropy or late_lr or width != 4):
        raise ValueError("Clip trial requires four original long streams")
    if late_lr and (not longer or vary or late_lambda or late_seats or late_entropy or width != 4):
        raise ValueError("LR trial requires the unmodified four-stream long control")
    if late_entropy and (not longer or vary or late_lambda or late_seats or reseed or width != 4):
        raise ValueError("Entropy trial requires the unmodified four-stream long control")
    if late_seats and (not longer or vary or late_lambda):
        raise ValueError("Seat trial requires fixed terrain and lambda with --longer")
    if vary and (not longer or late_lambda):
        raise ValueError("Vary terrain only in fixed-lambda long runs")
    if reseed and not longer:
        raise ValueError("Reseeding requires --longer")
    if late_lambda and not longer:
        raise ValueError("Late lambda requires --longer")
    if longer and not rotate:
        raise ValueError("Longer run requires rotation")
    if rotate and not tether:
        raise ValueError("Rotation requires --extended --tether")
    if tether and not extended:
        raise ValueError("Frozen reference requires --extended")
    anchor = None
    if extended and (width != 4 or mixed or balanced or long_segment or slow_decay):
        raise ValueError("Extended control requires four original streams")
    if slow_decay and (long_segment or mixed or balanced or width != 4):
        raise ValueError("Decay experiment requires the original four streams")
    lam = .999 if slow_decay else .995
    if long_segment and (mixed or balanced or width != 1):
        raise ValueError("Long segment uses one lane per update")
    horizon = 2048 if long_segment else 512
    blocks = (61440 if longer else 40960 if extended else 10240) // horizon
    if balanced and (mixed or width != 4):
        raise ValueError("Balanced experiment requires four lanes and one anchor")
    if width not in (1, 4):
        raise ValueError(width)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    seed = train.OUT/ROOT/f"step{START}.pt"
    if not torch.cuda.is_available() or hashlib.sha256(seed.read_bytes()).hexdigest() != PIN:
        raise RuntimeError("Require CUDA and pinned seed")
    opponents = ["step3241984.pt"]*4
    if mixed:
        opponents[1::2] = ["step1815552.pt", "step3323904.pt"]
    dest = train.OUT/("pair77801" if pair and not late_k else "pair77501" if pair else "mixk70301" if late_k and reseed else "mixk70001" if late_k else "weight69801" if seat_weight and reseed else "weight69601" if seat_weight else "anchor69401" if late_anchor and reseed else "anchor69001" if late_anchor else "shift68701" if rare_shift else "shift68501" if shift else "adv68301" if late_adv else "clip68101" if late_clip and reseed else "clip67901" if late_clip else "lr67701" if late_lr and reseed else "lr67401" if late_lr else "entropy67201" if late_entropy else "seats66501" if late_seats and reseed else "seats66601" if late_seats else "terrain66201" if vary and reseed else "terrain66101" if vary else "retry65801" if reseed and late_lambda else "base65801" if reseed else "credit65501" if late_lambda else "long65401" if longer else "rotate64901" if rotate else "tether64501" if tether else "extend64201" if extended else "decay64101" if slow_decay else "segment64001" if long_segment else "balanced63901" if balanced else "mixed6492" if mixed else "streams6492")/f"batch{horizon*width}"
    if credit:
        blocks = 100
        dest = train.OUT/("credit78601" if independent_credit else "credit78301")/f"span{credit}"
    if action_cap == 12288:
        dest = train.OUT/'cap79101'/('78601' if independent_credit else '78301')
    if balance_anchor:
        if not (independent_credit and credit == 512 and action_cap == 8192):
            raise ValueError("Requires credit78601 span512 reference")
        dest = train.OUT/"seat106401"/"span512"
    if hq_context:
        if balance_anchor or credit != 512 or action_cap != 8192:
            raise ValueError("Requires matching span512 control")
        dest = train.OUT/("hq107701" if independent_credit else "hq108101")/"span512"
    dest.mkdir(parents=True, exist_ok=False)
    archive = dest/"league"
    archive.mkdir()
    net, _ = load(ROOT+seed.name)
    net.train().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    ck = torch.load(seed, map_location="cpu", weights_only=True)
    opt.load_state_dict(ck["optimizer"])
    if hq_context:
        net.enable_hq()
        opt.param_groups[0]["params"].append(net.hq.weight)
    hashes = {}
    steps = START
    ages = [0]*4
    print("START", width, flush=True)
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(1, initializer=init,
                   initargs=(opponent,), mp_context=mp.get_context("spawn"))) for opponent in opponents]
        for f in [w.submit(torch.get_num_threads) for w in workers]:
            if f.result() != 1:
                raise RuntimeError("Unexpected CPU threads")
        for block in range(blocks):
            span = credit if block>=80 else None
            if span:
                horizon = 1024
            offset = 200000 if independent_credit else 100000 if reseed and block >= 80 else 0
            if late_lr and block == 80:
                for group in opt.param_groups:
                    group["lr"] *= 0.5
            if late_lambda and block == 80:
                lam = .999
            for first in range(0,4,width):
                train.check()
                start = perf_counter()
                weights = pickle.dumps({k:v.cpu() for k,v in net.state_dict().items()})
                jobs = [workers[i].submit(sample, i, block, weights, 1+i%2 if balanced or (late_seats and block >= 80) else None, horizon, lam, rotate, offset, "pair" if pair else vary, late_k, span, action_cap, balance_anchor) for i in range(first,first+width)]
                payloads = [f.result() for f in jobs]
                batch, digest = unpack(payloads)
                stats = [pickle.loads(p)[1] for p in payloads]
                for i,r in enumerate(stats, first):
                    if balanced and any(x["seat"] != 1+i%2 for x in [r, *r["completed"]]):
                        raise ValueError("Seat drift")
                    ages[i] += horizon - sum(g["age"] for g in r["completed"])
                    if (ages[i] != (r["age"] if r["cut"] else 0)
                            or any(x["version"] not in (ROTATION + ("K",) if late_k and block >= 80 else ROTATION if rotate and block >= 20 else (opponents[i],))
                                   for x in [r, *r["completed"]])
                            or r["gae_lambda"] != lam
                            or r["reward_nonzero"] != len(r["completed"])):
                        raise ValueError("Invalid trajectory")
                mid = perf_counter()
                torch.manual_seed(71300+offset+(steps-START)//512)
                if tether and block == 20:
                    anchor = deepcopy(net).eval().requires_grad_(False)
                kl_log = []
                entropy_coef = .005 if late_entropy and block >= 80 else .01
                clip_eps = .1 if late_clip and block >= 80 else .2
                clip_log = [] if late_clip else None
                adv_stats = {} if late_adv else None
                adv_cap = 3.0 if late_adv and block >= 80 else None
                anchor_coef = .05 if late_anchor and block >= 80 else .1
                weights_by_action = None
                if seat_weight and block >= 80:
                    from .seat_weight import actor_weights
                    weights_by_action, seat_log = actor_weights(stats, horizon)
                loss = train.optimize(net, opt, batch, anchor=anchor, kl_log=kl_log, entropy_coef=entropy_coef, clip_eps=clip_eps, clip_log=clip_log, anchor_coef=anchor_coef, actor_weights=weights_by_action, adv_cap=adv_cap, adv_stats=adv_stats)
                if anchor is not None and len(kl_log) != 3*width*horizon//32:
                    raise ValueError("Missing KL updates")
                torch.cuda.synchronize()
                end = perf_counter()
                if not math.isfinite(loss):
                    raise ValueError("Invalid loss")
                steps += horizon*width
                model = {k:v.cpu() for k,v in net.state_dict().items()}
                path = archive/f"step{steps}.pt"
                snap = dict(model=model, steps=steps, rev=train.REV, count_power=0.)
                torch.save(snap, path)
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                if first+width == 4:
                    full = dict(snap, optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                                shaping_id="control_v1", update=steps//512, width=width,
                                optimizer_updates=len(hashes), block=block)
                    torch.save(full, dest/"latest.tmp")
                    os.replace(dest/"latest.tmp",dest/"latest.pt")
                    if extended and (block+1) % 20 == 0:
                        (dest/f"step{steps}.pt").write_bytes((dest/"latest.pt").read_bytes())
                        (dest/f"audit{steps}.json").write_text(json.dumps(hashes))
                row = dict(steps=steps, horizon=horizon, width=width, first=first, block=block, loss=loss,
                           device=str(next(net.parameters()).device), digest=digest, lanes=stats,
                           sample_s=mid-start, update_s=end-mid, save_s=perf_counter()-end)
                if hq_context or credit is not None:
                    from . import TERRAIN
                    from .hq_segments import annotate
                    boards = torch.stack([state[0] for state in batch[0]])
                    mask = (boards[:,TERRAIN.index("h")]>0) & (boards[:,9]>0)
                    assert (mask.sum((1,2))==1).all()
                    flags = (mask & (boards[:,20]<0)).flatten(1).any(1).tolist()
                    annotate(stats, flags, horizon)
                    row["hq_occupied"] = sum(flags)
                if hq_context:
                    row["hq_norm"] = float(net.hq.weight.detach().norm())
                if span:
                    row["gae_span"] = span
                    row["trajectory"] = hashlib.sha256(b"".join(
                        a.tobytes() for payload in payloads for a in pickle.loads(payload)[0][:-2])).hexdigest()
                if late_adv:
                    row.update(adv_cap=adv_cap, adv_stats=adv_stats)
                if late_clip:
                    if len(clip_log) != 192:
                        raise ValueError("Missing PPO ratio diagnostics")
                    row["clip_eps"] = clip_eps
                    row["ratio_outside"] = torch.stack(clip_log).mean().item()
                if late_lr:
                    row["learning_rates"] = [group["lr"] for group in opt.param_groups]
                if late_entropy:
                    row["entropy_coef"] = entropy_coef
                if reseed or independent_credit or hq_context:
                    row["seed_offset"] = offset
                if weights_by_action is not None:
                    row["seat_weight"] = seat_log
                if late_anchor:
                    row["anchor_coef"] = anchor_coef
                if tether:
                    row["anchor_kl"] = torch.stack(kl_log).mean().item() if kl_log else None
                with (dest/"metrics.jsonl").open("a") as f:
                    print(json.dumps(row, allow_nan=False), file=f)
                print("UPDATE", width, steps, row["device"], loss, flush=True)
                del batch,payloads,jobs
    if steps != START + (245760 if credit else blocks*4*horizon) or len(hashes) != blocks*4//width:
        raise ValueError("Incomplete stream trial")
    for name, digest in hashes.items():
        if hashlib.sha256((archive/name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    if not extended:
        (dest/f"step{steps}.pt").write_bytes((dest/"latest.pt").read_bytes())
    (dest/"audit.json").write_text(json.dumps(hashes))
    print("VERIFIED",width,len(hashes),flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("width", type=int, choices=[1,4])
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--long-segment", action="store_true")
    p.add_argument("--slow-decay", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--tether", action="store_true")
    p.add_argument("--late-lambda", action="store_true")
    p.add_argument("--late-k", action="store_true")
    p.add_argument("--seat-weight", action="store_true")
    p.add_argument("--late-anchor", action="store_true")
    p.add_argument("--late-adv", action="store_true")
    p.add_argument("--late-clip", action="store_true")
    p.add_argument("--late-lr", action="store_true")
    p.add_argument("--late-entropy", action="store_true")
    p.add_argument("--late-seats", action="store_true")
    p.add_argument("--rare-shift", action="store_true")
    p.add_argument("--credit", type=int, choices=[512,1024])
    p.add_argument("--pair", action="store_true")
    p.add_argument("--shift", action="store_true")
    p.add_argument("--vary", action="store_true")
    p.add_argument("--reseed", action="store_true")
    p.add_argument("--longer", action="store_true")
    p.add_argument("--rotate", action="store_true")
    run(**vars(p.parse_args()))
