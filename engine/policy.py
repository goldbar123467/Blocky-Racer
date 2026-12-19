"""Actor-critic policies over the (4, 64, 64) uint8 observation plus 6 side inputs.

    policy = Policy("nature").cuda()
    logits, value = policy(obs_u8, aux)        # (B, 9), (B,)

"nature": 3-layer Nature CNN (32 -> 64 -> 64), the fast drafting backbone.
"impala": Impala-style residual stacks (16 -> 32 -> 32), for multi-seed generalisation.
"""

from __future__ import annotations

import math

import torch
from torch import nn

N_ACTIONS = 9
N_AUX = 6


def _init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class NatureCNN(nn.Sequential):
    out_features = 64 * 4 * 4

    def __init__(self, in_ch: int = 4):
        super().__init__(
            _init(nn.Conv2d(in_ch, 32, 8, stride=4)), nn.ReLU(inplace=True),
            _init(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(inplace=True),
            _init(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(inplace=True),
            nn.Flatten(),
        )


class _Residual(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = _init(nn.Conv2d(ch, ch, 3, padding=1))
        self.c2 = _init(nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.c2(torch.relu(self.c1(torch.relu(x))))


class ImpalaCNN(nn.Sequential):
    out_features = 32 * 8 * 8

    def __init__(self, in_ch: int = 4, widths=(16, 32, 32)):
        layers, ch = [], in_ch
        for w in widths:
            layers += [_init(nn.Conv2d(ch, w, 3, padding=1)), nn.MaxPool2d(3, stride=2, padding=1), _Residual(w), _Residual(w)]
            ch = w
        super().__init__(*layers, nn.ReLU(inplace=True), nn.Flatten())


class Policy(nn.Module):
    def __init__(self, backbone: str = "nature", hidden: int = 512):
        super().__init__()
        self.backbone = backbone
        self.encoder = {"nature": NatureCNN, "impala": ImpalaCNN}[backbone]()
        self.aux = nn.Sequential(_init(nn.Linear(N_AUX, 64)), nn.ReLU(inplace=True))
        self.core = nn.Sequential(_init(nn.Linear(self.encoder.out_features + 64, hidden)), nn.ReLU(inplace=True))
        self.actor = _init(nn.Linear(hidden, N_ACTIONS), gain=0.01)
        self.critic = _init(nn.Linear(hidden, 1), gain=1.0)

    def forward(self, obs: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """obs: (B, 4, 64, 64) uint8; aux: (B, 6) float. Returns logits (B, 9), value (B,)."""
        # Under BF16 autocast the pixels go straight to bfloat16 (half the memory of float32).
        dtype = torch.bfloat16 if torch.is_autocast_enabled() else torch.float32
        x = obs.to(dtype=dtype, memory_format=torch.channels_last).mul_(1.0 / 255.0)
        h = self.core(torch.cat([self.encoder(x), self.aux(aux.to(x.dtype))], dim=1))
        return self.actor(h).float(), self.critic(h).float().squeeze(-1)


def load_policy(path, device="cuda") -> tuple[Policy, dict]:
    """Load a checkpoint written by the trainer. Returns (policy in eval mode, metadata)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    policy = Policy(ck["backbone"], ck["hidden"]).to(device).to(memory_format=torch.channels_last)
    policy.load_state_dict(ck["model"])
    return policy.eval(), {k: v for k, v in ck.items() if k != "model"}
