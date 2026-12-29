"""Bounded neural PUCT over legal atomic actions. No tree is persisted."""
from math import sqrt
from random import Random
import torch
from bots.rl.kestrel_bot import encode, play
from bots.search.monte_carlo_bot import search_copy


class Node:
    def __init__(self, net, g):
        self.player = g.current_player
        state, self.edges = encode(g)
        dist, value = net([state])
        self.prior = dist.probs[0].tolist()
        self.value = max(-1., min(1., value.item()/2))
        self.n = [0]*len(self.edges)
        self.w = [0.]*len(self.edges)
        self.children = {}

    def select(self):
        scale = 1.5*sqrt(1+sum(self.n))
        return max(range(len(self.edges)), key=lambda i:
                   (self.w[i]/self.n[i] if self.n[i] else self.value)
                   + scale*self.prior[i]/(1+self.n[i]))


def backup(path, player, value):
    for node,i in path:
        node.n[i] += 1
        node.w[i] += value if node.player == player else -value


class MerlinBot:
    def __init__(self, net, seed, simulations=8, budget=128):
        self.net, self.rng = net, Random(seed)
        self.draw = Random(seed+1)
        self.simulations, self.budget = simulations, budget
        self.calls = self.changed = self.depth = self.swaps = 0

    @torch.inference_mode()
    def search(self, game, root):
        for _ in range(self.simulations):
            g = search_copy(game)
            assert g.rng is not game.rng
            g.rng.seed(self.rng.getrandbits(64))
            node, path = root, []
            while True:
                i = node.select()
                path.append((node,i))
                edge = node.edges[i]
                play(g,edge)
                if g.game_over:
                    backup(path,root.player,0 if g.winner is None else
                           (1 if g.winner == root.player else -1))
                    break
                self.swaps += int(g.current_player != node.player)
                # Attack evasion can yield distinct descendants of the same edge.
                key = (i,tuple((u.x,u.y,u.health) for u in g.units)
                       if edge.kind == "attack" else None)
                if key not in node.children:
                    child = node.children[key] = Node(self.net,g)
                    backup(path,child.player,child.value)
                    break
                node = node.children[key]
            self.depth = max(self.depth,len(path))
        assert sum(root.n) == self.simulations
        return root.n

    @torch.inference_mode()
    def act(self, g):
        root = Node(self.net,g)
        weights = root.prior
        if self.calls < self.budget and any(e.kind == "attack" for e in root.edges):
            weights = self.search(g,root)
            self.calls += 1
        # A shared random draw couples the policy and visit distributions.
        draw = self.draw.random()
        def sample(w):
            threshold = draw*sum(w)
            for i,v in enumerate(w):
                threshold -= v
                if threshold < 0:
                    return i
            raise ArithmeticError("invalid distribution")
        i = sample(weights)
        self.changed += int(i != sample(root.prior))
        play(g,root.edges[i])
