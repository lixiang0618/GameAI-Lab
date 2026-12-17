"""Compare decisions on fixed positions from the earlier Beginner game."""
from random import Random
from time import perf_counter

from decision_space.tree import start
from . import MonteCarloBot, SimpleBot, actions, play

# Red action indices from the old match, used only to reconstruct inputs.
PREFIX = (
    0, 0, 0, 12, 0, 0, 15, 13, 0, 12, 0, 0, 15, 15, 17, 13, 0, 0, 17, 30,
    16, 13, 12, 0, 15, 0, 0, 14, 11, 0, 18, 18, 11, 14, 0, 16, 0, 0, 153,
    10, 23, 9, 5, 4, 10, 1, 14, 0, 16, 0, 155, 0, 9, 119, 6, 105, 21, 0,
    2, 1, 3, 2, 14, 0, 0, 159, 151, 134, 3, 2, 1, 2, 0, 3, 27, 0, 12, 0,
    0, 150, 1, 127, 10, 121, 0, 2, 5, 15, 32, 14, 14, 0, 16,
)


def evaluate(g):
    bot = MonteCarloBot(g, 1, samples=2)
    t = perf_counter()
    selected = bot.choose_action()
    assert all(sum(c.values()) == bot.samples for c in bot.report.values())
    print("round",g.turn_number+1,"options",len(bot.report),"leaders",len(bot.leaders),
          "unfinished",sum(c["unfinished"] for c in bot.report.values()),
          "seconds",round(perf_counter()-t,3),selected,flush=True)
    print("chosen",dict(bot.report[selected]), bot.steps[selected],bot.scores[selected],
          "distinct scores",len(set(bot.scores.values())),flush=True)
    if len(bot.report)<10:
        for edge,c in bot.report.items():
            print(edge.kind,edge.unit,edge.dst,dict(c),bot.steps[edge],bot.scores.get(edge),flush=True)


def main():
    g = start()
    enemy = SimpleBot(g,2,rng=Random(21))
    evaluate(g)
    for slot in PREFIX:
        if g.current_player==2:
            enemy.take_turn()
            if g.turn_number==6:
                evaluate(g)
        play(g,actions(g)[slot])
    assert g.turn_number==9 and len(actions(g))==3
    evaluate(g)


if __name__=="__main__":
    main()
