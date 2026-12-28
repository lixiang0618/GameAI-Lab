"""Offline training-only labels from cloned engine transitions, never script choices."""
from copy import deepcopy
from . import encode, play


def label(g):
    """Return one legal HQ Seize and its immediate terminal outcome, if offered."""
    player = g.current_player
    if g.game_over or not any(u.player == player and (t := g.grid.get_tile(u.x, u.y)).type == "h"
                              and t.player == 3-player for u in g.units):
        return None
    state, edges = encode(g)
    for i, edge in enumerate(edges):
        if edge.kind != "seize" or g.grid.get_tile(*edge.src).type != "h":
            continue
        clone = deepcopy(g)
        play(clone, edge)
        win = clone.game_over and clone.winner == player and clone.end_reason == "hq_capture"
        assert win == (g.get_unit_at_position(*edge.src).health >= g.grid.get_tile(*edge.src).health)
        return dict(state=state, index=i, win=win, player=player, turn=g.turn_number)
    return None
