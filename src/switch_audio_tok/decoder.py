from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PROPERTY_NAMES
from .property_heads import PropertyStreamOutput


class SpectralReconstructionDecoder(nn.Module):
    """Information-completeness decoder reconstructing 50 Hz log-Mel from active property streams.

    Used during Stage-1 tokenizer training (when all switches are ON) to guarantee
    that the union of all 6 factorized streams preserves *all* acoustic detail with
    no blind spots. Not needed at inference time for Audio-LLM understanding.
    """

    def __init__(
        self,
        token_dim: int = 256,
        hidden_dim: int = 384,
        n_mels: int = 128,
    ) -> None:
        super().__init__()
        self.stream_projs = nn.ModuleDict(
            {name: nn.Linear(token_dim, hidden_dim) for name in PROPERTY_NAMES}
        )
        self.fuse_norm = nn.LayerNorm(hidden_dim)
        self.conv_net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, n_mels, kernel_size=1),
        )

    def forward(
        self,
        streams: Dict[str, PropertyStreamOutput],
        target_frames: int,
    ) -> torch.Tensor:
        """Fuse all active property streams -> reconstructed log-Mel [B, target_frames, n_mels]."""
        acc = None
        for name, stream in streams.items():
            proj = self.stream_projs[name](stream.tokens)  # [B, T_prop, H]
            # Upsample to target 50 Hz timeline via linear interpolation
            up = F.interpolate(
                proj.transpose(1, 2),
                size=target_frames,
                mode="linear",
                align_corners=False,
            )  # [B, H, target_frames]
            acc = up if acc is None else (acc + up)

        assert acc is not None, "At least one stream must be provided to reconstruct."
        h = self.fuse_norm(acc.transpose(1, 2)).transpose(1, 2)
        recon_mel = self.conv_net(h).transpose(1, 2)  # [B, target_frames, n_mels]
        return recon_mel
