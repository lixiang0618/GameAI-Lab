"""Record nested duel budgets and learner-only truncations on one trajectory."""
from itertools import product
import json
import sys
import torch
from .duel import load
from .eval_pool import ordered
from .evaluate import BOARDS
from .independent_trial import Independent
from .train import OUT, check, setup, outcome, position_stats

PATHS = dict(mixk="mixk70001/batch2048/step3569664.pt",
             ordinary="warn73101_ordinary/step3610624.pt",
             warning="warn73101_warning/step3610624.pt")
REFS = {73401: "control_v1/step3241984.pt", 73501: "control_v1/step1815552.pt"}
MAPS = ("valley", "forward", "open")


def play(left, right, seed, board, seat):
    game, _ = setup(seed, seat, "self", BOARDS[board])
    torch.manual_seed(seed)
    base = seed*100 + MAPS.index(board)*10 + seat*2
    actors = {seat: Independent(left, True, base), 3-seat: Independent(right, True, base+1)}
    frames = {}

    def record(key):
        frames[key] = dict(moves=[actors[i].steps for i in (1, 2)],
                           result=outcome(game, seat), **position_stats(game, seat))

    while not game.game_over:
        p = game.current_player
        actor = actors[p]
        if game.turn_number >= 200 and "round200" not in frames:
            record("round200")
        if actor.steps in (4096, 8192, 16384):
            frames.setdefault(str(actor.steps), dict(moves=[actors[i].steps for i in (1, 2)],
                              result="open", **position_stats(game, seat)))
            if p == seat:
                record(f"own{actor.steps}")
            if actor.steps == 16384:
                break
        if actor.steps % 128 == 0:
            check()
        actor.act(game)
    record("end")
    return dict(seed=seed, seat=seat, board=board, base=base, frames=frames, reason=game.end_reason)


def run(first):
    reference = REFS[first]
    torch.set_num_threads(1)
    nets = {k: load(v)[0] for k,v in PATHS.items()}
    ref = load(reference)[0]
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(seed, board, seat, model):
        return dict(play(nets[model], ref, seed, board, seat), model=model,
                    path=PATHS[model], reference=reference)

    jobs = product(range(73401,73409), MAPS, (1,2), PATHS)
    for row in ordered(job, jobs, first):
        name = "{seed}-{board}-{seat}-{model}.json".format(**row)
        with (root/name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, row["frames"]["end"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 73401)
