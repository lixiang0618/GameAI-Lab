"""Headless baseline. Run from the repository root."""
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from bootstrap import ROOT, REV

sys.path.insert(0, str(ROOT))
from reinforcetactics.core.game_state import GameState
from reinforcetactics.game.bot import RandomBot, SimpleBot

MAP = [row.split() for row in (
    "p p p p p p p",
    "h_1 b_1 p f p p p",
    "p p p p p p p",
    "p p p f p b_2 h_2",
    "p p p p p p p",
)]


def new_game(seed: int, limit: int = 40) -> GameState:
    return GameState(np.array(MAP, dtype=object), num_players=2, seed=seed, max_turns=limit)


def play(seed: int, simple: int, directory: Path = Path("outputs"), limit: int = 40) -> dict:
    game = new_game(seed, limit)
    bots = {simple: SimpleBot(game, simple, rng=random.Random(seed + 1)),
            3-simple: RandomBot(game, 3-simple, rng=random.Random(seed + 2))}
    initial = game.to_dict()
    start = perf_counter()
    while not game.game_over:
        seat = game.current_player
        bots[seat].take_turn()
        if game.current_player == seat and not game.game_over:
            raise RuntimeError("Bot failed to pass control")
    elapsed = perf_counter() - start
    outcome = ("timeout" if game.end_reason == "max_turns_draw" else
               "draw" if game.winner is None else "win" if game.winner == simple else "loss")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"seed{seed}-simple{simple}.json"
    # Upstream prints Unicode status icons even on legacy Windows consoles.
    if getattr(sys.stdout, "encoding", None) == "gbk" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not game.save_replay_to_file(str(path)):
        raise OSError(path)
    data = json.loads(path.read_text(encoding="utf8"))
    data["tempoforge"] = dict(schema=1, revision=REV, seed=seed, terrain=MAP,
                              players={i: type(b).__name__ for i, b in bots.items()},
                              initial=initial, winner=game.winner, reason=game.end_reason)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    return dict(seed=seed, simple=simple, outcome=outcome, reason=game.end_reason,
                rounds=game.turn_number, actions=len(game.action_history),
                seconds=elapsed, replay=str(path))


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    counts = {k: sum(r["outcome"] == k for r in rows) for k in ("win", "loss", "draw", "timeout")}
    seconds = sum(r["seconds"] for r in rows)
    return dict(matches=n, **counts, win_rate=counts["win"]/n,
                mean_rounds=sum(r["rounds"] for r in rows)/n, mean_seconds=seconds/n,
                actions_per_second=sum(r["actions"] for r in rows)/seconds)


if __name__ == "__main__":
    matches = [play(seed, seat) for seed in (7, 19, 31) for seat in (1, 2)]
    report = json.dumps(dict(summary=summarize(matches), matches=matches), indent=2)
    Path("outputs/report.json").write_text(report, encoding="utf8")
    print(report)

