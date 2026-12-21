"""Matched one-action perturbation excluding HQ entry, diagnostic only."""
from .probe66901_trial import Probe, run


class Placebo(Probe):
    placebo = True


if __name__ == "__main__":
    run(Placebo, 66801, archive=67001)
