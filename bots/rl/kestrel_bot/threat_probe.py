"""Paired frozen responses to naturally occurring incursions. No PPO data."""
import argparse
import hashlib
import json

import torch

from . import encode
from .duel import load
from .hq_trace import HQTrace
from .threat_trial import invaded
from .train import OUT, check, outcome, position_stats, respond, setup

SOURCE = "defense6412/control_v1/step3323904.pt"
CANDIDATES = {arm: f"threat6492/{arm}/control_v1/step3364864.pt"
              for arm in ("ordinary", "threat")}
FIRST = 58301
HORIZON = 10


def reach(net, bot, seat, seed):
    game, enemy = setup(seed, seat, bot)
    torch.manual_seed(10*seed + seat)
    respond(game, seat, enemy)
    for step in range(257):
        if game.game_over:
            break
        if invaded(game, seat):
            digest = hashlib.sha256()
            for t in encode(game)[0]:
                digest.update(t.numpy().tobytes())
            return game, enemy, step, digest.hexdigest()
        if step < 256:
            net.act(game)
            respond(game, seat, enemy)
    return None


def probe(policy, game, enemy, seat, seed):
    start = game.turn_number
    torch.manual_seed(10000000 + 10*seed + seat)
    trace = HQTrace(policy)
    cleared = None
    actions = 0
    while not game.game_over and game.turn_number - start < HORIZON:
        if actions % 128 == 0:
            check()
        trace.act(game)
        actions += 1
        respond(game, seat, enemy)
        if not game.game_over and cleared is None and not invaded(game, seat):
            cleared = actions
    result = outcome(game, seat)
    return dict(result=result, reason=game.end_reason, actions=actions,
                lost_hq=result == "loss" and game.end_reason == "hq_capture",
                first_clear=cleared, occupied=None if game.game_over else invaded(game, seat),
                turns=trace.turns, position=position_stats(game, seat))


def run(first=FIRST):
    torch.set_num_threads(1)
    source = load(SOURCE)[0]
    models = {arm: load(path)[0] for arm, path in CANDIDATES.items()}
    dest = OUT/"threat6492"/f"probe-{first}"
    dest.mkdir(exist_ok=True)
    for bot in ("K", "B"):
        for seat in (1, 2):
            hits = 0
            for seed in range(first, first+48):
                if hits >= 6:
                    break
                path = dest/f"{bot}-{seat}-{seed}.json"
                if path.exists():
                    hits += int(json.loads(path.read_bytes())["hit"])
                    continue
                check()
                state = reach(source, bot, seat, seed)
                row = dict(bot=bot, seat=seat, seed=seed, hit=state is not None,
                           horizon=HORIZON, source=SOURCE, candidates=CANDIDATES)
                if state is not None:
                    g, enemy, steps, digest = state
                    row.update(prefix=steps, digest=digest, initial=position_stats(g, seat))
                    row["ordinary"] = probe(models["ordinary"], g, enemy, seat, seed)
                    repeat = reach(source, bot, seat, seed)
                    if repeat is None or repeat[2:] != (steps, digest):
                        raise RuntimeError("Different starting observation")
                    row["threat"] = probe(models["threat"], *repeat[:2], seat, seed)
                    hits += 1
                    print(bot, seat, seed, hits, row["ordinary"]["lost_hq"],
                          row["threat"]["lost_hq"], flush=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row))
                tmp.replace(path)
            print("STRATUM", bot, seat, hits, flush=True)
    print("PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=FIRST)
    run(parser.parse_args().first)
