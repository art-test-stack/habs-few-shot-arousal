"""Meta-train a rank-4 REVE initialization for separate six-rating adapters."""

import torch
from benchmark.protocol import participant_groups
from fewshot_arousal import OFFSET_SHRINKAGE

SHOTS = 6


def pool_tokens(tokens):
    groups = tokens.tensor_split(3, dim=2)
    return torch.cat([group.float().mean(dim=(1, 2)) for group in groups], dim=1)
