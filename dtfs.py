"""Deterministic projection of one SEIZE attempt in standard 1v1."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SeizeState:
    turn: int
    actor: int
    hp: int
    paralysis: int
    move: bool
    act: bool
    haste: bool
    refreshed: bool
    moved: bool
    distance: int
    kind: str
    owner: int | None
    points: int
    maximum: int
    regen: bool
    done: bool
    winner: int | None
    reason: str | None


def seize(s):
    event = dict(captured=False, game_over=False, structure_type=s.kind)
    if (s.done or s.turn != s.actor or s.hp <= 0 or s.paralysis > 0
            or not s.act or s.kind not in ("h", "b", "t") or s.owner == s.actor):
        return s, event
    take = s.hp >= s.points
    win = take and s.kind == "h" and s.owner is not None
    nxt = replace(s, owner=s.actor if take else s.owner,
                  points=s.maximum if take else s.points-s.hp, regen=False,
                  done=win, winner=s.actor if win else None,
                  reason="hq_capture" if win else None,
                  move=s.haste, act=s.haste, refreshed=s.haste, haste=False,
                  moved=False if s.haste else s.moved,
                  distance=0 if s.haste else s.distance)
    event.update(captured=take, game_over=win, damage=s.hp, remaining_hp=nxt.points)
    return nxt, event
