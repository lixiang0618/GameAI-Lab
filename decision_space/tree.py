"""Strategy-independent decision space. One edge = one engine action and its chance outcome."""
import gzip
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from arena import GameState, np
from bootstrap import REV
from .valley import VALLEY
from reinforcetactics.core.actions import ACTOR_KEYS

OUTPUT = Path("outputs/atlas")
SEED = 19


def start() -> GameState:
    return GameState(np.array(VALLEY, dtype=object), num_players=2,
                     seed=SEED, max_turns=None)


@dataclass(frozen=True)
class Edge:
    kind: str
    src: tuple | None = None
    dst: tuple | None = None
    unit: str | None = None
    evade: bool | None = None
    probability: float = 1.0

    def apply(self, state: GameState) -> GameState:
        child = state.clone_for_search()
        args = {}
        if self.kind == "create_unit":
            args = dict(unit_type=self.unit, x=self.dst[0], y=self.dst[1])
        elif self.kind != "end_turn":
            args[ACTOR_KEYS[self.kind]] = child.get_unit_at_position(*self.src)
            if self.kind == "move":
                args.update(to_x=self.dst[0], to_y=self.dst[1])
            elif self.dst is not None:
                args["target"] = child.get_unit_at_position(*self.dst)
        if self.evade is not None:
            # Split the engine's only stochastic event, consuming exactly one draw.
            rng = child.rng
            rng.random()
            child.rng = FixedRoll(self.evade)
        result = child.apply_action(self.kind, args)
        if not result.accepted:
            raise ValueError(self)
        if self.evade is not None:
            child.rng = rng
            assert result.result["evade"] == self.evade
        return child


class FixedRoll:
    def __init__(self, evade: bool):
        self.value = 0.0 if evade else 0.99

    def random(self) -> float:
        return self.value


def choices(g: GameState) -> list[Edge]:
    if g.game_over:
        return []
    result = []
    for kind, actions in g.get_legal_actions().items():
        if kind == "end_turn":
            if actions:
                result.append(Edge(kind))
            continue
        for a in actions:
            if kind == "create_unit":
                result.append(Edge(kind, dst=(a["x"],a["y"]), unit=a["unit_type"]))
                continue
            u = a[ACTOR_KEYS[kind]]
            src = (u.x, u.y)
            dst = None
            if kind == "move":
                dst = (a["to_x"], a["to_y"])
            elif "target" in a:
                t = a["target"]
                dst = (t.x, t.y)
                if kind == "attack" and u.type == "R":
                    p = g.mechanics.preview_attack(u, t, g.grid, g.units,
                                                   g.damage_model, g.teams)["evade_chance"]
                    if p:
                        result.extend([Edge(kind,src,dst,u.type,True,p),
                                       Edge(kind,src,dst,u.type,False,1-p)])
                        continue
            result.append(Edge(kind,src,dst,u.type))
    return result


def build(depth: int) -> dict:
    """Stream a prefix in preorder. Never declare frontier nodes draws."""
    from .resources import check, guarded_output
    OUTPUT.mkdir(exist_ok=True, parents=True)
    levels, ends = Counter(), Counter()
    path = OUTPUT / f"tree-{depth}.jsonl.gz"
    with guarded_output(path) as f:
        def visit(g, parent, edge, level, quiet=0):
            idx = sum(levels.values())
            if idx % 512 == 0:
                check(path, f.tell())
            levels[level] += 1
            if g.game_over:
                ends[g.end_reason] += 1
            idle = quiet >= 6 and not g.game_over
            f.write(json.dumps([idx,parent,level,vars(edge) if edge else None,
                                g.current_player,g.turn_number,g.winner,'idle_cut' if idle else g.end_reason],
                               separators=(",",":"))+"\n")
            if level < depth and not idle and not g.game_over:
                for e in choices(g):
                    visit(e.apply(g),idx,e,level+1,quiet+1 if e.kind=='end_turn' else 0)
        visit(start(),None,None,0)
    result = dict(revision=REV,seed=SEED,depth=depth,levels=dict(levels),
                  count=sum(levels.values()),terminals=dict(ends))
    (OUTPUT / f"summary-{depth}.json").write_text(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    import sys
    print(build(int(sys.argv[1]) if len(sys.argv)>1 else 6))
