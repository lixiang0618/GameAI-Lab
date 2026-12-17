"""One uncapped Valley game. Keep the replay outside the search tree."""
from pathlib import Path
from random import Random
from time import perf_counter
import csv
import json
import sys
from decision_space.tree import start
from . import MonteCarloBot, SimpleBot, play


def tie_order(game):
    # Same terminal score: prefer capture, attacks, recruitment and closing distance.
    enemies = [(u.x,u.y) for u in game.units if u.player != game.current_player]
    def rank(edge):
        if edge.kind == "move":
            x,y = edge.dst
            return (4,min((abs(x-a)+abs(y-b) for a,b in enemies),default=0))
        return ({"seize":0,"attack":1,"create_unit":2,"end_turn":5}.get(edge.kind,3),0)
    return rank


def run():
    out = Path("outputs/mc-beginner-forward")
    out.mkdir(parents=True, exist_ok=True)
    game = start()
    bot = MonteCarloBot(game, 1, samples=2)
    opponent = SimpleBot(game, 2, rng=Random(21))
    begin = perf_counter()
    with (out/"steps.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["round","action","unit","src","dst","legal","samples","unfinished","seconds"])
        while not game.game_over:
            if game.current_player == 2:
                opponent.take_turn()
                continue
            t = perf_counter()
            e = bot.choose_action(stop_at_ceiling=True, tie_key=tie_order(game))
            elapsed = perf_counter()-t
            n = sum(sum(c.values()) for c in bot.report.values())
            missing = sum(c["unfinished"] for c in bot.report.values())
            log.writerow([game.turn_number+1,e.kind,e.unit,e.src,e.dst,len(bot.report),
                          n,missing,round(elapsed,6)])
            f.flush()
            play(game,e)
            if e.kind=="end_turn":
                print(game.turn_number+1,len(game.units),len(game.action_history),
                      round(perf_counter()-begin,2),flush=True)
    print(game.winner,game.end_reason,game.turn_number+1,len(game.action_history),
          round(perf_counter()-begin,2))
    path = out/"game.json"
    if not game.save_replay_to_file(str(path)):
        raise OSError(path)
    replay = json.loads(path.read_text(encoding="utf8"))
    info = replay["game_info"]
    assert info["game_over"] and info["max_turns"] is None
    assert (info["winner"],info["end_reason"]) == (game.winner,game.end_reason)
    assert len(replay["actions"]) == len(game.action_history)


if __name__=="__main__":
    sys.stdout.reconfigure(errors="replace")
    run()
