"""Flat Monte Carlo for the two-seat, no-fog research game."""
from collections import Counter
from dataclasses import replace
from random import Random

from decision_space.tree import choices
from reinforcetactics.game.bot import AdvancedBot, MasterBot, MediumBot, RandomBot, SimpleBot
from reinforcetactics.core.actions import ACTOR_KEYS


BOTS = {b.__name__: b for b in (SimpleBot, RandomBot, MediumBot, AdvancedBot, MasterBot)}


def actions(g):
    # One player decision for an attack, regardless of its chance outcomes.
    return list(dict.fromkeys(replace(e, evade=None, probability=1.0) for e in choices(g)))


def play(g, edge):
    if edge.evade is not None:
        raise ValueError("The engine must sample evasion")
    args = {}
    if edge.kind == "create_unit":
        args.update(unit_type=edge.unit, x=edge.dst[0], y=edge.dst[1])
    elif edge.src is not None:
        args[ACTOR_KEYS[edge.kind]] = g.get_unit_at_position(*edge.src)
        if edge.kind == "move":
            args.update(to_x=edge.dst[0], to_y=edge.dst[1])
        elif edge.dst is not None:
            args["target"] = g.get_unit_at_position(*edge.dst)
    if not g.apply_action(edge.kind, args).accepted:
        raise ValueError(edge)


class MonteCarloBot:
    def __init__(self, game, player, samples=4, seed=19, policy="MediumBot", budget=5000):
        if samples < 1 or budget < 1 or game.num_players != 2:
            raise ValueError("Expected two players and positive budgets")
        self.game, self.player = game, player
        self.samples, self.seed = samples, seed
        self.policy, self.budget = BOTS[policy], budget
        self.report = {}

    def rollout(self, edge, seed):
        g = self.game.clone_for_search()
        g.rng.seed(3*seed)
        play(g, edge)
        bots = {p:self.policy(g, p, rng=Random(3*seed+p)) for p in (1,2)}
        while not g.game_over:
            if len(g.action_history) >= self.budget:
                return "unfinished"
            p = g.current_player
            bots[p].take_turn()
            if not g.game_over and g.current_player == p:
                raise RuntimeError("Rollout failed to pass control")
        if g.end_reason == "max_turns_draw":
            return "unfinished"
        if g.winner is None:
            return "draw"
        return "win" if g.winner == self.player else "loss"

    def choose_action(self, *, stop_at_ceiling=False, tie_key=None):
        if self.game.game_over or self.game.current_player != self.player:
            raise ValueError("Not this bot's turn")
        options = actions(self.game)
        if tie_key is not None:
            options.sort(key=tie_key)
        self.report = {a:Counter() for a in options}
        if len(options) == 1:
            return options[0]
        for a in options:
            for seed in range(self.seed,self.seed+self.samples):
                self.report[a][self.rollout(a,seed)] += 1
            # First maximum wins ties, so later options cannot change this choice.
            if stop_at_ceiling and self.report[a]["win"] == self.samples:
                return a
        def score(a):
            c = self.report[a]
            n = self.samples-c["unfinished"]
            return (c["win"]-c["loss"])/n if n else float("-inf")
        best = max(options,key=score)
        if score(best) == float("-inf"):
            raise RuntimeError("No terminal samples for any candidate")
        return best

    def take_turn(self):
        while not self.game.game_over and self.game.current_player == self.player:
            play(self.game,self.choose_action())
