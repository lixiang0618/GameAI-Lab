"""Replay archived CPU rollouts without learning. Reject any digest drift."""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import torch
from . import speed_trial as s, TERRAIN
from .hq_segments import annotate


def replay(i, block, weights, horizon, offset, detail=False):
    hits = []
    act = s.policy.act

    def observe(g, **kwargs):
        hits.append(any(u.player != g.current_player and
                        (t := g.grid.get_tile(u.x, u.y)).type == "h" and
                        t.player == g.current_player for u in g.units))
        if detail and hits[-1]:
            hits[-1] = dict(s.train.position_stats(g, g.current_player),
                            durability=t.health, maximum=t.max_health, seat=g.current_player)
        return act(g, **kwargs)

    s.policy.act = observe
    try:
        data = s.sample(i, block, weights, horizon=horizon, rotate=True,
                        seed_offset=offset, late_k=True, gae_span=512 if block >= 80 else None)
        return data, hits
    finally:
        s.policy.act = act


def run(name, detail=False):
    root = s.train.OUT / name / "span512"
    rows = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
    net, _ = s.load(s.ROOT + "step3323904.pt")
    net.enable_hq()
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(1, initializer=s.init)) for _ in range(4)]
        for b, row in enumerate(rows):
            if b:
                path = root / "league" / f"step{rows[b-1]['steps']}.pt"
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
            weights = pickle.dumps(net.state_dict())
            jobs = [w.submit(replay, i, b, weights, row["horizon"], row["seed_offset"], detail)
                    for i, w in enumerate(workers)]
            payloads, hits = zip(*(j.result() for j in jobs))
            batch, digest = s.unpack(payloads)
            assert digest == row["digest"], (name, b, digest)
            boards = torch.stack([x[0] for x in batch[0]])
            mask = (boards[:, TERRAIN.index("h")] > 0) & (boards[:, 9] > 0)
            flags = (mask & (boards[:, 20] < 0)).flatten(1).any(1).tolist()
            assert flags == list(map(bool, sum(hits, []))) and sum(flags) == row["hq_occupied"]
            annotate(row["lanes"], flags, row["horizon"])
            data = row["lanes"]
            if detail:
                data = [[[j, hit] for j, hit in enumerate(lane) if hit] for lane in hits]
            print(json.dumps([name, b, digest, data]), flush=True)
    assert len(rows) == 100


if __name__ == "__main__":
    torch.set_num_threads(1)
    import sys
    for name in ("hq108101", "hq107701"):
        run(name, "--detail" in sys.argv)
    print("REPLAY_COMPLETE")
