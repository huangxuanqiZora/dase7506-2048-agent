"""Small board networks used by the distillation policy and PPO extractor."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.wrappers import NUM_CHANNELS


class BoardCNN(nn.Module):
    """A compact CNN policy head over the one-hot board tensor."""

    def __init__(self, in_channels: int = NUM_CHANNELS, features_dim: int = 256, n_actions: int = 4):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, features_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(features_dim, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))


class BoardMLP(nn.Module):
    """Flattened one-hot MLP policy head."""

    def __init__(self, in_channels: int = NUM_CHANNELS, hidden: int = 256, n_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * 4 * 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_net(kind: str = "cnn", **kwargs) -> nn.Module:
    if kind == "cnn":
        return BoardCNN(**kwargs)
    if kind == "mlp":
        return BoardMLP(**kwargs)
    raise ValueError(f"unknown net kind: {kind}")


def save_policy(net: nn.Module, path: str | Path, kind: str, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "state_dict": net.state_dict(), "meta": meta or {}}, path)


def load_policy(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    net = build_net(payload.get("kind", "cnn"))
    net.load_state_dict(payload["state_dict"])
    net.to(device)
    net.eval()
    return net, payload.get("meta", {})
