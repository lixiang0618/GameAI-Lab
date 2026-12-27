"""Opt-in seat allocation for the frozen 3241984 opponent only."""


class SeatBudget:
    def __init__(self, index):
        self.order = (1 + index % 2, 2 - index % 2)
        self.steps = {1: 0, 2: 0}

    def choose(self, version, fallback):
        if version != "step3241984.pt":
            return fallback
        return min(self.order, key=self.steps.get)

    def finish(self, game):
        if game["version"] == "step3241984.pt":
            self.steps[game["seat"]] += game["age"]


if __name__ == "__main__":
    from .stream_trial import run
    run(4, extended=True, tether=True, rotate=True, longer=True,
        late_k=True, credit=512, independent_credit=True, balance_anchor=True)
