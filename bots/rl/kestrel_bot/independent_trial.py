"""Keep engine seeds paired, separate sampling streams by board and seat."""
from itertools import product
import json
import torch
from . import encode
from .canonical_trial import Canonical
from .duel import duel, load
from .eval_pool import ordered
from .train import OUT


class Independent(Canonical):
    def __init__(self, policy, sort_edges, seed):
        super().__init__(policy, sort_edges)
        self.rng = torch.Generator().manual_seed(seed).get_state()
        self.steps = 0
        self.error = 0.

    @torch.no_grad()
    def act(self, game):
        if self.steps % 128 == 0:
            state, _ = encode(game)
            board, info, edges = state
            rows = edges.tolist()
            order = sorted(range(len(rows)), key=rows.__getitem__)
            a, _ = self.policy([state])
            b, _ = self.policy([(board, info, edges[order])])
            diff = (a.probs[:, order] - b.probs).abs().max().item()
            if not diff < 1e-5:
                raise ValueError(diff)
            self.error = max(self.error, diff)
        self.steps += 1
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.rng)
            result = super().act(game)
            self.rng = torch.get_rng_state()
            return result


def run(first=62601):
    torch.set_num_threads(1)
    root = OUT / f"independent{first}"
    root.mkdir(exist_ok=False)
    paths = ["streams6492/batch2048/step3364864.pt", "control_v1/step3241984.pt"]
    left, right = [load(p)[0] for p in paths]
    boards = ("valley", "forward", "open")

    def match(board, seed, seat, sort):
        base = seed * 100 + boards.index(board) * 10 + seat * 2
        players = [Independent(left, sort, base), Independent(right, sort, base + 1)]
        g = duel(*players, seed, seat, 16384, board)
        return dict(g, board=board, checkpoints=paths, sort_edges=sort, base=base,
                    errors=[p.error for p in players])

    jobs = product(boards, range(first, first+8), (1, 2), (True, False))
    for g in ordered(match, jobs, first):
        path = root / "{board}-{seed}-{seat}-{sort_edges}.json".format(**g)
        with path.open("x") as out:
            json.dump(g, out)
        print(path.name, g["result"], g["errors"], flush=True)
    print("INDEPENDENT_COMPLETE")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, choices=(62501, 62601), default=62601)
    run(parser.parse_args().first)
