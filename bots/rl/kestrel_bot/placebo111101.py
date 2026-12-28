"""Double precision diagnostic with an adjacent nonwinning placebo."""
from .threshold111001 import Threshold, run, torch


class Placebo(Threshold):
    fp64 = True
    offsets = (0, 1, 2)

    def report(self, delta):
        assert delta.dtype == torch.float64
        cross = delta[:, 0]-delta[:, 1]
        same = delta[:, 1]-delta[:, 2]
        excess = cross-same
        print("cross/placebo/excess", cross.mean().item(), same.mean().item(),
              excess.mean().item(), "median", excess.median().item(),
              "positive", (excess > 0).sum().item(), "N", len(delta))


if __name__ == "__main__":
    run(Placebo(), seed_offset=1501101)
