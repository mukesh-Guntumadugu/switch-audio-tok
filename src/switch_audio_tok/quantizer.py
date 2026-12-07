from __future__ import annotations

from typing import Sequence, Tuple
import torch
import torch.nn as nn


class FiniteScalarQuantizer(nn.Module):
    """Finite Scalar Quantization (FSQ, Mentzer et al., ICLR 2024).

    Maps continuous vectors onto a bounded integer hypercube without any learned
    codebook lookup table—eliminating codebook collapse and VQ commitment tuning
    while providing exact discrete token IDs for storage, caching, or audio LMs.
    """

    def __init__(
        self,
        in_dim: int,
        levels: Sequence[int] = (8, 8, 5, 5),
        out_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        if any(l < 2 for l in self.levels):
            raise ValueError(f"All FSQ levels must be >= 2, got {self.levels}")

        self.fsq_dim = len(self.levels)
        self.out_dim = out_dim or in_dim

        self.project_in = nn.Linear(in_dim, self.fsq_dim)
        self.project_out = nn.Linear(self.fsq_dim, self.out_dim)

        levels_t = torch.tensor(self.levels, dtype=torch.int64)
        basis = torch.cumprod(
            torch.cat([torch.ones(1, dtype=torch.int64), levels_t[:-1]]),
            dim=0,
        )
        self.register_buffer("_levels", levels_t, persistent=False)
        self.register_buffer("_basis", basis, persistent=False)

    @property
    def codebook_size(self) -> int:
        size = 1
        for l in self.levels:
            size *= l
        return size

    def _bound(self, z: torch.Tensor) -> torch.Tensor:
        """Bound each channel to match its discrete integer grid."""
        eps = 1e-3
        levels = self._levels.to(dtype=z.dtype)
        half_l = (levels - 1.0) * (1.0 - eps) / 2.0
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0).to(dtype=z.dtype)
        shift = torch.tan(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def _quantize_ste(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bounded = self._bound(z)
        rounded = torch.round(bounded)
        # Straight-through estimator
        q = bounded + (rounded - bounded).detach()

        levels = self._levels.to(dtype=z.dtype)
        half_width = torch.floor(levels / 2.0)
        normalized = q / half_width  # roughly [-1, 1]

        # Shift rounded values to non-negative integer indices per dimension
        indices_per_dim = (rounded + half_width).to(torch.int64)
        indices_per_dim = torch.clamp(indices_per_dim, min=torch.zeros_like(self._levels), max=self._levels - 1)
        token_ids = (indices_per_dim * self._basis).sum(dim=-1)
        return normalized, token_ids

    def indices_to_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Reconstruct quantized token embeddings from integer FSQ IDs."""
        levels = self._levels
        basis = self._basis
        # Unpack mixed-radix digits
        digits = (token_ids.unsqueeze(-1) // basis) % levels
        half_width = torch.floor(levels.to(dtype=self.project_out.weight.dtype) / 2.0)
        normalized = (digits.to(dtype=self.project_out.weight.dtype) - half_width) / half_width
        return self.project_out(normalized)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize [B, T, in_dim] -> (quantized_embeds [B, T, out_dim], token_ids [B, T])."""
        z = self.project_in(x)
        q_norm, token_ids = self._quantize_ste(z)
        out = self.project_out(q_norm)
        return out, token_ids
