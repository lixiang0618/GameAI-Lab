"""Frozen mirror diagnostic. Reorient observations, never select actions by rule."""
import argparse
import json
import torch
from . import SIZE, encode, play
from .duel import load
from .evaluate import match
from .hq_trace import HQTrace
from .train import OUT


def reflect(state):
    board, info, edges = state
    flipped = board.flip(-1)
    # Channel 36 is the unit's original x. Keep absent-unit padding zero.
    flipped[36] = torch.where(flipped[20] != 0, 1 - flipped[36], 0.)
    flipped[40] = board[40]
    result = edges.clone()
    coords = result[:, 2:4]
    valid = (coords >= 0) & (coords < SIZE * SIZE)
    coords[valid] += SIZE - 1 - 2 * (coords[valid] % SIZE)
    return flipped, info, result


def undo_clockwise(state):
    """Map the known clockwise Valley variant back to training orientation."""
    board, info, edges = state
    rotated = torch.rot90(board, 1, (-2, -1))
    x, y = rotated[36:38].clone()
    rotated[36] = y
    rotated[37] = torch.where(rotated[20] != 0, 1 - x, 0.)
    rotated[40:42] = board[40:42]
    result = edges.clone()
    coords = result[:, 2:4]
    valid = (coords >= 0) & (coords < SIZE * SIZE)
    idx = coords[valid]
    coords[valid] = (SIZE - 1 - idx % SIZE) * SIZE + idx // SIZE
    return rotated, info, result


class Reflected:
    def __init__(self, policy, transform=reflect):
        self.policy = policy
        self.transform = transform

    @torch.no_grad()
    def act(self, game):
        state, actions = encode(game)
        dist, value = self.policy([self.transform(state)])
        selected = dist.sample()
        # Edge order stays fixed. Diagnostics and engine use native coordinates.
        play(game, actions[selected.item()])
        return state, selected.item(), dist.log_prob(selected).item(), value.item()


def run(checkpoint, first):
    policy, steps = load(checkpoint)
    root = (OUT / checkpoint).parent / f"reflected-{steps}-{first}"
    root.mkdir(exist_ok=True)
    from .eval_pool import ordered
    def play_one(board, bot, seed, seat):
        observer = HQTrace(Reflected(policy))
        result = match(observer, bot, seed, seat, 4096, "mirror")
        result.update(board="mirror", checkpoint=checkpoint, reflected=True,
                      hq_turns=observer.turns)
        return result

    jobs = []
    paths = []
    for bot in ("K", "B"):
        for seed in range(first, first + 4):
            for seat in (1, 2):
                path = root / f"mirror-{bot}-{seed}-{seat}.json"
                if path.exists():
                    continue
                jobs.append(("mirror", bot, seed, seat))
                paths.append(path)
    for path, result in zip(paths, ordered(play_one, jobs, first), strict=True):
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result))
        temp.replace(path)
        print(path.name, result["result"], result["reason"], flush=True)


def orientation_test(checkpoint, first):
    policy, steps = load(checkpoint)
    root = (OUT / checkpoint).parent / f"orientation-{steps}-{first}"
    root.mkdir(exist_ok=True)
    for board, transform in (("mirror", reflect), ("rotate", undo_clockwise)):
        for bot in ("AdvancedBot", "MasterBot"):
            for seed in range(first, first + 4):
                for seat in (1, 2):
                    for mode in ("native", "aligned"):
                        path = root / f"{board}-{bot}-{seed}-{seat}-{mode}.json"
                        if path.exists():
                            continue
                        observer = HQTrace(policy if mode == "native" else Reflected(policy, transform))
                        result = match(observer, bot, seed, seat, 4096, board)
                        result.update(board=board, checkpoint=checkpoint, orientation=mode,
                                      hq_turns=observer.turns)
                        temp = path.with_suffix(".tmp")
                        temp.write_text(json.dumps(result))
                        temp.replace(path)
                        print(path.name, result["result"], result["reason"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--orientation-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    (orientation_test if args.orientation_test else run)(args.checkpoint, args.first)
