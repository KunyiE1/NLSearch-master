from typing import Optional, Sequence

import torch
from torch import nn


class HierarchicalBYScorer(nn.Module):
    """Shared layers for peak encoding, cleavage convolution and scoring."""

    def __init__(
        self,
        cell_hidden_dim: int = 16,
        cell_embedding_dim: int = 16,
        cleavage_channels: Sequence[int] = (32, 64),
        kernel_size: int = 3,
        head_hidden_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not cleavage_channels:
            raise ValueError("cleavage_channels must not be empty")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd so cleavage length is preserved")

        # Bias-free layers and SiLU(0)=0 keep padded cells at zero. Distant
        # valid peaks can carry intensity, but the explicit g factor
        # below still suppresses them before hard peak selection.
        self.cell_encoder = nn.Sequential(
            nn.Conv2d(2, cell_hidden_dim, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(cell_hidden_dim, cell_embedding_dim, kernel_size=1, bias=False),
            nn.SiLU(),
        )
        self.peak_selector = nn.Conv2d(cell_embedding_dim, 1, kernel_size=1, bias=False)

        ion_feature_dim = cell_embedding_dim + 1  # selected vector + selected score
        in_channels = 2 * ion_feature_dim  # b and y remain identifiable after concatenation
        padding = kernel_size // 2
        blocks = []
        for out_channels in cleavage_channels:
            blocks.extend(
                [
                    nn.Conv1d(
                        in_channels,
                        int(out_channels),
                        kernel_size=kernel_size,
                        padding=padding,
                        bias=False,
                    ),
                    nn.SiLU(),
                ]
            )
            in_channels = int(out_channels)
        self.cleavage_encoder = nn.ModuleList(blocks)

        self.score_head = nn.Sequential(
            nn.Linear(in_channels, head_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 1),
        )
