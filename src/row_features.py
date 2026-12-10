"""Learn 2048 row transitions from examples; extract features of predicted moves."""

import numpy as np
import torch
from torch import nn


class LearnedAfterstates(nn.Module):
    feature_names = ("merge_score", "neighbour_gap", "equal_neighbour_ranks", "corner_max_level",
                     "empties", "sum_ranks", "max_rank")

    def __init__(self, coefficients=None):
        super().__init__()
        shape = (1024, 5, 4)
        weights = torch.zeros(shape) if coefficients is None else torch.as_tensor(coefficients, dtype=torch.float32)
        if weights.shape != shape:
            raise ValueError(f"Expected fitted coefficients of shape {shape}")
        self.register_buffer("coefficients", weights)
        self.register_buffer("pair_idx", torch.triu_indices(4, 4, offset=1))
        self.register_buffer("pattern_weights", 2 ** torch.arange(10))

    def row_model(self, x):
        equal = x[..., self.pair_idx[0]] == x[..., self.pair_idx[1]]
        pattern = (torch.cat((x != 0, equal), dim=-1) * self.pattern_weights).sum(-1)
        params = self.coefficients[pattern]
        return ((params[..., :4, :] * x.unsqueeze(-1)).sum(-2) + params[..., 4, :]).round()

    def afterstates(self, x):
        """Predict boards following UP, RIGHT, DOWN and LEFT before tile spawns."""
        x = x.float()
        cols = x.transpose(-1, -2)
        views = torch.stack((cols, x.flip((-1,)), cols.flip((-1,)), x), dim=1)
        up, right, down, left = self.row_model(views).unbind(1)
        return torch.stack((up.transpose(-1, -2), right.flip((-1,)),
                            down.flip((-1,)).transpose(-1, -2), left), dim=1)

    def forward(self, x):
        """Return raw action features [B, 4, 7] from tile levels [B, 4, 4]."""
        after = self.afterstates(x)
        x = x.float()
        merge = (after * torch.exp2(after)).sum((-1, -2)) - (x * torch.exp2(x)).sum((-1, -2))[:, None]
        dx, dy = after.diff(dim=-1), after.diff(dim=-2)
        gap = dx.abs().sum((-1, -2)) + dy.abs().sum((-1, -2))
        equal = ((dx == 0) * after[..., :, :-1]).sum((-1, -2)) + ((dy == 0) * after[..., :-1, :]).sum((-1, -2))
        maximum = after.amax((-1, -2))
        corner = maximum * (after[..., ::3, ::3] == maximum[..., None, None]).any(-1).any(-1)
        return torch.stack((merge, gap, equal, corner, (after == 0).sum((-1, -2)), after.sum((-1, -2)), maximum), -1)


def fit_coefficients():
    """Fit each occupancy/equality class using independent simulator labels for levels 0..6."""
    from src import game

    rows = np.indices((7,) * 4, dtype=np.uint8).reshape(4, -1).T
    padded = np.pad(rows, ((0, -len(rows) % 4), (0, 0)))
    targets = np.concatenate([game.apply_move(board, 3)[0] for board in padded.reshape(-1, 4, 4)])[:len(rows)]
    left, right = np.triu_indices(4, 1)
    flags = np.column_stack((rows != 0, rows[:, left] == rows[:, right]))
    groups = flags @ (2 ** np.arange(10))
    design = np.column_stack((rows, np.ones(len(rows))))
    coefficients = np.zeros((1024, 5, 4), dtype=np.float32)
    for group in np.unique(groups):
        take = groups == group
        coefficients[group] = np.linalg.lstsq(design[take], targets[take], rcond=None)[0]
    return torch.from_numpy(coefficients)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with parser.parse_args().output.open("xb") as stream:
        torch.save(fit_coefficients(), stream)
