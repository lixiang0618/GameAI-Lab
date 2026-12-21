"""Diagnostic only. Replay 66801 with one legal intervention, never train or rank."""
import torch
from . import KINDS, TERRAIN
from .guard66801_trial import Guard
from .approach66701_trial import run


class Probe(Guard):
    placebo = False

    def __init__(self, policy):
        super().__init__(policy)
        self.event = None
        self.original = policy.policy
        policy.policy = self.observe

    def observe(self, states):
        output = self.original(states)
        # Independent checks permutation invariance before its actual sorted call.
        board, _, edges = states[0]
        self.current = board, edges
        return output

    def choose(self, dist):
        sample = dist.sample().item()
        board, edges = self.current
        h = ((board[TERRAIN.index("h")] > 0) & (board[9] > 0)).flatten().nonzero().item()
        enemy = (board[20].flatten() < 0).nonzero().flatten()
        distance = (enemy // 15 - h // 15).abs() + (enemy % 15 - h % 15).abs()
        if not ((distance > 0) & (distance <= 4)).any():
            return sample
        mask = (edges[:, 0] == KINDS.index("move")) & (edges[:, 3] == h)
        if not mask.any():
            return sample
        p = dist.probs.flatten()
        alt = int(p.masked_fill(~mask, -1).argmax())
        if self.placebo:
            # Condition on changing the original move, exclude HQ entry.
            eligible = ~mask
            eligible[sample] = False
            weights = p.masked_fill(~eligible, 0)
            if not weights.sum():
                return sample
            rng = torch.Generator().manual_seed(67001 + self.policy.steps)
            alt = int(torch.multinomial(weights, 1, generator=rng))
        self.event = dict(step=self.policy.steps, mass=float(p[mask].sum()),
                          original=edges[sample].tolist(), alternative=edges[alt].tolist())
        return alt

    def act(self, game):
        turn = game.turn_number
        if self.event is None:
            self.policy.choose = self.choose
        decision = super().act(game)
        if self.event is not None and self.policy.policy != self.original:
            self.snapshots[turn]["probe"] = self.event
            self.policy.policy = self.original
            del self.policy.choose
            self.current = None
        return decision


if __name__ == "__main__":
    run(Probe, 66801, archive=66901)
