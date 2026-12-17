"""Replay an original match as a navigable path, checking each engine action."""
from .tree import Edge, start, choices
from demo import BOTS
import random


def recorded_path() -> list[Edge]:
    game = start()
    bots = {i: BOTS[name](game,i,rng=random.Random(game.seed+1))
            for i,name in enumerate(("AdvancedBot","MasterBot"),1)}
    while not game.game_over:
        bots[game.current_player].take_turn()
    path = []
    state = start()
    for record in game.action_history:
        kind = record["type"]
        def matches(edge):
            if edge.kind != kind:
                return False
            if kind == "create_unit":
                return edge.unit == record["unit_type"] and edge.dst == (record["x"],record["y"])
            if kind == "end_turn":
                return True
            if state.get_unit_at_position(*edge.src).unit_id != record.get("actor_unit_id", record.get("attacker_unit_id")):
                return False
            if kind == "move":
                return edge.dst == (record["to_x"],record["to_y"])
            if kind == "seize":
                return True
            return (state.get_unit_at_position(*edge.dst).unit_id == record["target_unit_id"]
                    and (edge.evade is None or edge.evade == record["evade"]))
        edge, = filter(matches, choices(state))
        state = edge.apply(state)
        actual = state.action_history[-1]
        assert all(actual[k] == v for k,v in record.items() if k != "timestamp")
        path.append(edge)
    assert state.game_over and state.winner == game.winner
    return path

def build_corridor() -> dict:
    """Expand all immediate alternatives along the reference match."""
    import gzip
    import json
    from collections import Counter
    from .tree import OUTPUT

    OUTPUT.mkdir(parents=True, exist_ok=True)
    g = start()
    path = recorded_path()
    counts = Counter()
    with gzip.open(OUTPUT/"match.jsonl.gz","wt",encoding="utf8") as out:
        for depth, chosen in enumerate(path):
            edges = choices(g)
            assert chosen in edges
            for e in edges:
                child = e.apply(g)
                record = dict(depth=depth, edge=vars(e), played=e==chosen,
                              winner=child.winner, reason=child.end_reason,
                              player=child.current_player, round=child.turn_number+1)
                out.write(json.dumps(record)+"\n")
                counts["branches"] += 1
                counts["terminals"] += int(child.game_over)
                counts["actions"] += int(e.evade is not False)
                if e==chosen:
                    following = child
            g = following
    result = dict(counts, path_length=len(path),winner=g.winner,reason=g.end_reason)
    (OUTPUT/"match-summary.json").write_text(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    print(build_corridor())
