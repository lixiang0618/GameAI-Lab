"""Sampled AlphaZero with autoregressive turn proposals on 15x15 Valley."""
from math import sqrt
from random import Random
import torch
from bots.rl.kestrel_bot import encode, play
from bots.search.monte_carlo_bot import search_copy


def turn(net,g,seed,record=None,limit=8192):
    """A seed identifies a conditional plan, not an engine luck outcome."""
    rng = Random(seed)
    player = g.current_player
    count = 0
    while g.current_player == player and not g.game_over and count < limit:
        state,edges = encode(g)
        dist,_ = net([state])
        i = rng.choices(range(len(edges)),weights=dist.probs[0].tolist())[0]
        if record is not None:
            record(state,i,player)
        play(g,edges[i])
        count += 1
    return count


class Node:
    def __init__(self,g,net,rng):
        self.p = g.current_player
        self.seeds = [rng.getrandbits(64) for _ in range(2)]
        self.n,self.w,self.children = [0,0],[0.,0.],[None,None]
        self.stochastic = any(u.type == "R" for u in g.units)
        if g.game_over:
            self.v = 0. if g.winner is None else (1. if g.winner == self.p else -1.)
        else:
            self.v = max(-1.,min(1.,net([encode(g)[0]])[1].item()/2))

    def visit(self,g,net,rng,stats,depth=0):
        if g.game_over:
            return self.v
        # Proposals already follow the prior. Give each sampled slot equal mass.
        i = max(range(2),key=lambda j: (self.w[j]/self.n[j] if self.n[j] else self.v)
                + .75*sqrt(1+sum(self.n))/(1+self.n[j]))
        cached = self.children[i]
        if cached is None or self.stochastic:
            sim = search_copy(g)
            assert sim.rng is not g.rng
            sim.rng.seed(rng.getrandbits(64))
            turn(net,sim,self.seeds[i])
            assert sim.game_over or sim.current_player != self.p
            if self.stochastic:
                # Re-sample engine chance independently, branch on observable state.
                state = None if sim.game_over else encode(sim)[0]
                key = (sim.winner,) if state is None else tuple(x.numpy().tobytes() for x in state)
                if cached is None:
                    cached = self.children[i] = {}
                pair = cached.get(key)
            else:
                pair = None
        else:
            pair = cached
        if pair is None:
            child = Node(sim,net,rng)
            if self.stochastic:
                cached[key] = (sim,child)
            else:
                self.children[i] = (sim,child)
            value = child.v
        else:
            sim,child = pair
            value = child.visit(sim,net,rng,stats,depth+1)
        if depth == 1:
            stats["replies"] += 1
        value = value if child.p == self.p else -value
        self.n[i] += 1
        self.w[i] += value
        return value


@torch.no_grad()
def search(net,g,rng,stats):
    root = Node(g,net,rng)
    before = g.rng.getstate()
    for _ in range(5):
        root.visit(g,net,rng,stats)
    assert sum(root.n)==5 and before == g.rng.getstate()
    stats["roots"] += 1
    stats["split"+str(min(root.n))] += 1
    # Sampling a plan by visit count gives a Monte Carlo cross-entropy target.
    return rng.choices(root.seeds,weights=root.n)[0]
