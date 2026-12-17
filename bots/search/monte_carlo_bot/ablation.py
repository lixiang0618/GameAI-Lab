"""Hold map, seat, seeds, tactical engine and real opponent fixed."""
import json
from . import AdvancedBot, MasterBot, MonteCarloBot
from .policy_search import HERE, duel, shortlist


class RandomFocus(MonteCarloBot):
    def select_focus(self):
        self.focus = self.tie_rng.choice(self.portfolio)


def main():
    portfolio = shortlist()
    assert portfolio == ("K", "B", "M")
    rows = []
    for opponent in (AdvancedBot, MasterBot):
        for seed in range(201, 206):
            for seat in (1, 2):
                for mode in (*portfolio, "random"):
                    result = duel(seed, seat, opponent_cls=opponent, record_open=True,
                                  portfolio=portfolio if mode=="random" else (mode,),
                                  planner=RandomFocus if mode=="random" else MonteCarloBot)
                    rows.append(dict(opponent=opponent.__name__, mode=mode, **result))
                print(opponent.__name__,seed,seat,[r["outcome"] for r in rows[-4:]],flush=True)
    (HERE/"ablation_eval.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
