from argparse import ArgumentParser
from time import perf_counter
from decision_space.tree import start
from . import MonteCarloBot, play


def main():
    p = ArgumentParser()
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--policy", default="MediumBot")
    p.add_argument("--budget", type=int, default=5000)
    args = p.parse_args()
    g = start()
    bot = MonteCarloBot(g, 1, **vars(args))
    t = perf_counter()
    best = bot.choose_action()
    for a,c in bot.report.items():
        print(a.unit,a.dst,dict(c),bot.scores.get(a))
    print("selected",best,"seconds",round(perf_counter()-t,3))
    play(g,best)
    print("after",g.current_player,g.player_gold,[(u.type,u.x,u.y) for u in g.units])


if __name__ == "__main__":
    main()
