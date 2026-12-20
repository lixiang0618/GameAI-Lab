"""Replay early economy on original and ownership-swapped openings, without training."""
import json
import torch
from .duel import load
from .evaluate import BOARDS
from .eval_pool import ordered
from .independent_trial import Independent
from .swapped_trial import swap
from .train import OUT, setup, position_stats


def run():
    torch.set_num_threads(1)
    root = OUT / "opening63801"
    root.mkdir(exist_ok=False)
    nets = {p: load(p)[0] for p in ("streams6492/batch2048/step3364864.pt", "control_v1/step3241984.pt")}

    def replay(path):
        old = json.loads(path.read_text())
        flip = json.loads((OUT / "flip63801" / path.name).read_text())
        assert flip == dict(old, experiment="flip63801")
        board = BOARDS[old["board"]]
        flipped = swap(board)
        assert flipped != board and flipped == [list(reversed(row)) for row in reversed(board)]
        def opening(layout):
            g, _ = setup(old["seed"], old["seat"], "self", layout)
            torch.manual_seed(old["seed"])
            actors = {p: Independent(nets[old["checkpoint"]], True, old["base"] + int(p != old["seat"]))
                      for p in (1, 2)}
            turns = []
            while len(turns) < 20 and not g.game_over:
                p = g.current_player
                before = int(g.player_gold[p])
                buys = []
                count = 0
                while not g.game_over and g.current_player == p:
                    gold = g.player_gold[p]
                    actors[p].act(g)
                    count += 1
                    assert count <= 512
                    if g.player_gold[p] < gold:
                        buys.append([g.units[-1].type, int(gold-g.player_gold[p])])
                turns.append(dict(player=p, gold=before, buys=buys, actions=count,
                                  digest=actors[p].digest.hexdigest(), **position_stats(g, 1)))
            return turns
        a, b = opening(board), opening(flipped)
        return path.name, dict(turns=a, identical=a == b, alternate=None if a == b else b)

    jobs = [(p,) for p in sorted((OUT / "seat63801").glob("*.json"))]
    assert len(jobs) == 96
    for name, data in ordered(replay, jobs, 63801):
        (root / name).write_text(json.dumps(data))
        print(name, data["identical"], flush=True)
    print("OPENING_COMPLETE")


if __name__ == "__main__":
    run()
