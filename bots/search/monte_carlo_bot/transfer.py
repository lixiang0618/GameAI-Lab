"""Paired zero-shot evaluation. Only the real opponent changes."""
import json
from . import AdvancedBot, MasterBot
from .policy_search import HERE, duel, shortlist


def main():
    policies = shortlist()
    rows = []
    output = HERE / "transfer_eval.json"
    for opponent in (AdvancedBot, MasterBot):
        for seed in range(201, 206):
            for seat in (1, 2):
                result = duel(seed, seat, portfolio=policies, opponent_cls=opponent)
                rows.append(dict(opponent=opponent.__name__, **result))
                print(opponent.__name__,seed,seat,result["outcome"],result["reason"],
                      result["final_round"],result["seconds"],flush=True)
                tmp = output.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8")
                tmp.replace(output)


if __name__ == "__main__":
    main()
