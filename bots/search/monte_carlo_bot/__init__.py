"""Flat Monte Carlo for the two-seat, no-fog research game."""
from collections import Counter
from dataclasses import replace
from random import Random
from math import fsum

from decision_space.tree import choices
from reinforcetactics.game.bot import AdvancedBot, MasterBot, MediumBot, RandomBot, SimpleBot
from reinforcetactics.core.actions import ACTOR_KEYS


BOTS = {b.__name__: b for b in (SimpleBot, RandomBot, MediumBot, AdvancedBot, MasterBot)}


BASE = {"win": 2, "draw": -1, "loss": -2}


def utility(outcome, steps, penalty=0.2, scale=500):
    """Bound the time cost below one point even in a very long game."""
    if not 0 <= penalty < 1 or not scale > 0 or steps < 0:
        raise ValueError("Invalid step cost parameters")
    return BASE[outcome] - penalty * steps / (steps + scale)


def search_copy(game):
    clone = game.clone_for_search()
    # Viewer closures bind to the real game. Use original engine methods in simulations.
    for name, value in list(vars(clone).items()):
        if getattr(value, "_viewer_hook", False) is True:
            delattr(clone, name)
    return clone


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
    def __init__(self, game, player, samples=4, seed=19, policy="MediumBot", budget=5000,
                 penalty=0.2, scale=500, portfolio=None):
        if samples < 1 or budget < 1 or game.num_players != 2:
            raise ValueError("Expected two players and positive budgets")
        self.portfolio = tuple(portfolio or ())
        self.plans = Counter()
        self.simulations = 0
        self.unfinished = 0
        self.focus = self.portfolio[0] if self.portfolio else None
        self.plan_rng = Random(seed)
        self.next_search = 0
        self.game, self.player = game, player
        self.samples, self.seed = samples, seed
        self.policy, self.budget = BOTS[policy], budget
        self.penalty, self.scale = penalty, scale
        self.scores, self.steps = {}, {}
        self.report = {}
        self.tie_rng = Random(f"flat-mc:{seed}:{player}")
        self.leaders = ()

    def rollout(self, edge, seed):
        g = search_copy(self.game)
        g.rng.seed(3*seed)
        initial = len(g.action_history)
        play(g, edge)
        bots = {p:self.policy(g, p, rng=Random(3*seed+p)) for p in (1,2)}
        while not g.game_over:
            if len(g.action_history) - initial >= self.budget:
                return "unfinished", len(g.action_history) - initial
            p = g.current_player
            bots[p].take_turn()
            if not g.game_over and g.current_player == p:
                raise RuntimeError("Rollout failed to pass control")
        if g.end_reason == "max_turns_draw":
            return "unfinished", len(g.action_history) - initial
        if g.winner is None:
            return "draw", len(g.action_history) - initial
        return ("win" if g.winner == self.player else "loss"), len(g.action_history) - initial

    def choose_action(self):
        if self.game.game_over or self.game.current_player != self.player:
            raise ValueError("Not this bot's turn")
        options = actions(self.game)
        self.report = {a: Counter() for a in options}
        self.leaders = ()
        self.scores = {}
        self.steps = {a: [] for a in options}
        for a in options:
            values = []
            for seed in range(self.seed, self.seed+self.samples):
                outcome, steps = self.rollout(a, seed)
                self.report[a][outcome] += 1
                if outcome != "unfinished":
                    self.steps[a].append(steps)
                    values.append(utility(outcome, steps, self.penalty, self.scale))
            if values:
                self.scores[a] = fsum(values) / len(values)
        scores = self.scores
        if not scores:
            raise RuntimeError("No terminal samples for any candidate")
        maximum = max(scores.values())
        self.leaders = tuple(a for a in options if scores.get(a) == maximum)
        return self.tie_rng.choice(self.leaders) if len(self.leaders)>1 else self.leaders[0]

    def plan_turn(self):
        from .policy_search import strategy
        g = self.game
        if g.game_over or g.current_player != self.player:
            raise ValueError("Not this bot's turn")
        available = {a["unit_type"] for a in g.get_create_actions(self.player)}
        if len(self.portfolio)>1 and g.turn_number >= self.next_search and available.intersection(self.portfolio):
            self.select_focus()
            self.next_search = g.turn_number+4
        self.plans[self.focus] += 1
        strategy(g,self.player,self.plan_rng,self.focus).take_turn()

    def select_focus(self):
        from .policy_search import strategy
        g = self.game
        self.scores = {}
        for focus in self.portfolio:
            values = []
            for j in range(self.samples):
                seed = f"{self.seed}:{g.turn_number}:{j}"
                sim = search_copy(g)
                sim.rng.seed(seed)
                bots = {self.player:strategy(sim,self.player,Random(seed+"us"),focus),
                        3-self.player:MediumBot(sim,3-self.player,rng=Random(seed+"them"))}
                self.simulations += 1
                while not sim.game_over and len(sim.action_history)<self.budget:
                    bots[sim.current_player].take_turn()
                if not sim.game_over or sim.end_reason=="max_turns_draw":
                    self.unfinished += 1
                    continue
                outcome = "win" if sim.winner==self.player else "loss" if sim.winner else "draw"
                values.append(utility(outcome,len(sim.action_history),self.penalty,self.scale))
            if values:
                self.scores[focus] = fsum(values)/len(values)
        if self.scores:
            best = max(self.scores.values())
            self.focus = self.tie_rng.choice([k for k,v in self.scores.items() if v==best])

    def take_turn(self):
        if self.portfolio:
            return self.plan_turn()
        while not self.game.game_over and self.game.current_player == self.player:
            play(self.game,self.choose_action())
