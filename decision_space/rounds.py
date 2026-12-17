"""Exact two-round history DAG for the pinned Valley opening (not a general endgame key)."""
from .resources import check, guarded_output
import json
from .tree import choices, start, OUTPUT

END = "end_turn"


def build():
    if any((OUTPUT/"red3").glob("*.gz")):
        raise RuntimeError("Saved segments depend on this prefix. Use decision_space.window to resume.")
    nodes, memo = [], {}

    def node(g, phase):
        p = g.current_player
        own = [u for u in g.units if u.player == p]
        # Only the current player's remaining actions matter until handover.
        # Full HP, no hostile in reach, no reachable neutral building in these rounds.
        if phase==1 or any(u.type=="S" and u.can_attack for u in own):
            units = tuple(sorted((u.x,u.y,u.type,u.can_move,u.can_attack,u.is_hasted,
                                  u.haste_cooldown,u.defence_buff_cooldown,u.attack_buff_cooldown,
                                  u.defence_buff_turns,u.attack_buff_turns) for u in own))
        elif any(u.can_move for u in own):
            units = tuple(sorted((u.x,u.y,u.type if u.can_move else "-") for u in own))
        else:
            units = tuple(sorted((u.x,u.y) for u in own if g.grid.get_tile(u.x,u.y).type=="b"))
        key = p,phase,g.player_gold[p],units
        if key in memo:
            return memo[key]
        idx = len(nodes)
        if idx % 128 == 0:
            check(OUTPUT/"two-rounds.json.gz")
        edges = []
        nodes.append(edges)
        for e in choices(g):
            if e.kind not in ("create_unit","move",END,"haste","attack_buff","defence_buff"):
                raise AssertionError(e)
            if e.kind!=END:
                target = node(e.apply(g),phase)
            elif phase==1:
                after = e.apply(g)
                # The other player passes ONLY to construct a local template.
                after.end_turn()
                target = node(after,2)
            else:
                target = -1
            edges.append([e.kind,e.src,e.dst,e.unit,target])
        memo[key] = idx
        return idx

    red = start()
    blue = start()
    blue.end_turn()
    roots = [node(red,1),node(blue,1)]
    return dict(roots=roots,nodes=nodes)


if __name__=="__main__":
    OUTPUT.mkdir(parents=True,exist_ok=True)
    graph=build()
    print(len(graph["nodes"]),sum(map(len,graph["nodes"])))
    with guarded_output(OUTPUT/"two-rounds.json.gz") as f:
        f.write('{"roots":'+json.dumps(graph["roots"])+',"nodes":[')
        for i,edges in enumerate(graph["nodes"]):
            if i%128==0:
                check(OUTPUT/"two-rounds.json.gz",f.tell())
            f.write(("," if i else "")+json.dumps(edges,separators=(",",":")))
        f.write("]}")
