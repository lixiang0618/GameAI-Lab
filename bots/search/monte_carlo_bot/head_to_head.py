"""Held-out head-to-head against the strongest offline pick on Medium."""
from functools import partial
import json
from .policy_search import HERE, duel, shortlist, strategy


def main():
    plans = shortlist()
    opponent = partial(strategy, focus=plans[0])
    rows = []
    for seed in range(401, 406):
        for seat in (1, 2):
            row = duel(seed, seat, portfolio=plans, opponent_cls=opponent, record_open=True)
            rows.append(row)
            print(seed, seat, row["outcome"], row["final_round"], flush=True)
    (HERE/"head_to_head.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
