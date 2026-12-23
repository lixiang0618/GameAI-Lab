"""Reachable valley starts from a frozen policy. Misses retain ordinary openings."""
import torch
from . import train
from .duel import load
from .independent_trial import Independent


def sample(net, seed, seat, limit=256):
    policy = Independent(net, True, seed * 100 + seat)
    g, enemy = train.setup(seed, seat, "K")
    x, y = [(i, j) for i in range(15) for j in range(15)
            if (tile := g.grid.get_tile(i, j)).type == "h" and tile.player == seat][0]
    last = None
    train.respond(g, seat, enemy)
    while not g.game_over and policy.steps < limit:
        if last != g.turn_number:
            last = g.turn_number
            distance = min((abs(u.x-x) + abs(u.y-y) for u in g.units
                            if u.player == 3-seat), default=99)
            if distance == 0:
                break
            if distance <= 4:
                return (g, enemy), (policy.steps, last, distance)
        policy.act(g)
        train.respond(g, seat, enemy)
    return train.setup(seed, seat, "K"), (policy.steps, None, None)


if __name__ == "__main__":
    torch.set_num_threads(1)
    net, steps = load("mixk70001/batch2048/step3569664.pt")
    assert steps == 3569664
    rng = torch.get_rng_state()
    for seat in (1, 2):
        assert sample(net, 172801, seat, 0)[1] == (0, None, None)
        for seed in range(172801, 172805):
            (game, bot), info = sample(net, seed, seat)
            assert info == sample(net, seed, seat)[1]
            if info[1] is not None:
                assert game.current_player == seat and not game.game_over
                Independent(net, True, seed).act(game)
                train.respond(game, seat, bot)
            print(seed, seat, info)
    assert torch.equal(rng, torch.get_rng_state())
