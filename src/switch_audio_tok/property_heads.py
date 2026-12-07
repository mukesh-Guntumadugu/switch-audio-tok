from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PropertyHeadSpec
from .quantizer import FiniteScalarQuantizer


@dataclass
class PropertyStreamOutput:
    """Output of a single active property switch head."""

    name: str
    tokens: torch.Tensor                  # [B, T_prop, token_dim] (quantized or continuous)
    token_ids: Optional[torch.Tensor]     # [B, T_prop] integer FSQ IDs if use_fsq=True
    pooled: torch.Tensor                  # [B, token_dim] clip-level summary for disentanglement
    aux: Dict[str, torch.Tensor]          # task-specific training predictions (only when training/requested)


class AttentiveMultiQueryPooling(nn.Module):
    """Compresses variable-length 50 Hz features into K static global tokens (e.g. timbre/speaker)."""

    def __init__(self, in_dim: int, out_dim: int, num_queries: int = 4, num_heads: int = 4) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.randn(1, num_queries, out_dim) * 0.02)
        self.kv_proj = nn.Linear(in_dim, out_dim)
        self.norm_q = nn.LayerNorm(out_dim)
        self.norm_kv = nn.LayerNorm(out_dim)
        self.attn = nn.MultiheadAttention(out_dim, num_heads=num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_dim] -> [B, num_queries, out_dim]
        b = x.shape[0]
        q = self.norm_q(self.queries.expand(b, -1, -1))
        kv = self.norm_kv(self.kv_proj(x))
        out, _ = self.attn(q, kv, kv, need_weights=False)
        out = q + out
        return out + self.ffn(out)


class PropertyStreamHead(nn.Module):
    """Independent, switchable property head operating at its own natural token rate.

    When switched OFF in SwitchConfig, this module is NEVER called in the forward pass.
    """

    def __init__(
        self,
        name: str,
        backbone_dim: int,
        token_dim: int,
        spec: PropertyHeadSpec,
        use_fsq: bool = True,
        dropout: float = 0.1,
        aux_config: Optional[Dict[str, int]] = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.spec = spec
        self.use_fsq = use_fsq
        self.token_dim = token_dim

        # Property-specific temporal compression from 50 Hz backbone
        if spec.downsample_stride == 0:
            # Static global tokens (e.g., timbre / speaker / synth texture)
            self.temporal = AttentiveMultiQueryPooling(
                in_dim=backbone_dim,
                out_dim=token_dim,
                num_queries=max(1, spec.num_global_tokens),
                num_heads=max(1, min(4, token_dim // 32)),
            )
            self.global_summary = None
        else:
            stride = spec.downsample_stride
            kernel = max(stride * 2 - 1, 3)
            padding = kernel // 2
            self.temporal = nn.Sequential(
                nn.Conv1d(
                    backbone_dim,
                    backbone_dim,
                    kernel_size=kernel,
                    stride=stride,
                    padding=padding,
                    groups=backbone_dim,
                ),
                nn.Conv1d(backbone_dim, token_dim, kernel_size=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.global_summary = (
                AttentiveMultiQueryPooling(
                    in_dim=backbone_dim,
                    out_dim=token_dim,
                    num_queries=1,
                    num_heads=max(1, min(4, token_dim // 32)),
                )
                if spec.include_global_token
                else None
            )

        self.pre_quant_norm = nn.LayerNorm(token_dim)
        self.quantizer = (
            FiniteScalarQuantizer(in_dim=token_dim, levels=spec.fsq_levels, out_dim=token_dim)
            if use_fsq
            else None
        )
        self.post_norm = nn.LayerNorm(token_dim)

        # Auxiliary supervision heads (used during Stage 1 training to enforce property specialization)
        aux_config = aux_config or {}
        self.aux_heads = nn.ModuleDict()
        if name == "speech" and "num_speech_classes" in aux_config:
            self.aux_heads["speech_logits"] = nn.Linear(token_dim, aux_config["num_speech_classes"])
        elif name == "prosody" and "num_prosody_dims" in aux_config:
            self.aux_heads["prosody_reg"] = nn.Linear(token_dim, aux_config["num_prosody_dims"])
        elif name == "rhythm":
            # Frame-level beat + downbeat activation logits (Beat-This! style) + global BPM regression
            self.aux_heads["beat_logits"] = nn.Linear(token_dim, 2)
            self.aux_heads["bpm_reg"] = nn.Linear(token_dim, 1)
        elif name == "harmony" and "num_harmony_classes" in aux_config:
            self.aux_heads["harmony_logits"] = nn.Linear(token_dim, aux_config["num_harmony_classes"])
        elif name == "timbre" and "num_timbre_classes" in aux_config:
            self.aux_heads["timbre_logits"] = nn.Linear(token_dim, aux_config["num_timbre_classes"])
        elif name == "scene" and "num_scene_classes" in aux_config:
            self.aux_heads["scene_logits"] = nn.Linear(token_dim, aux_config["num_scene_classes"])

    def forward(self, backbone_feats: torch.Tensor, return_aux: bool = False) -> PropertyStreamOutput:
        """Encode 50 Hz backbone features [B, T_50, D_bb] into property tokens."""
        if self.spec.downsample_stride == 0:
            h = self.temporal(backbone_feats)  # [B, K, token_dim]
        else:
            h = self.temporal(backbone_feats.transpose(1, 2)).transpose(1, 2)  # [B, T_prop, token_dim]
            if self.global_summary is not None:
                # Prepend 1 global summary token (e.g., global BPM/meter token for rhythm)
                g = self.global_summary(backbone_feats)  # [B, 1, token_dim]
                h = torch.cat([g, h], dim=1)

        h = self.pre_quant_norm(h)
        if self.quantizer is not None:
            tokens, token_ids = self.quantizer(h)
        else:
            tokens, token_ids = h, None
        tokens = self.post_norm(tokens)
        pooled = tokens.mean(dim=1)  # [B, token_dim]

        aux: Dict[str, torch.Tensor] = {}
        if return_aux:
            if self.name == "speech" and "speech_logits" in self.aux_heads:
                aux["speech_logits"] = self.aux_heads["speech_logits"](tokens)
            elif self.name == "prosody" and "prosody_reg" in self.aux_heads:
                aux["prosody_reg"] = self.aux_heads["prosody_reg"](tokens)
            elif self.name == "rhythm":
                # Token 0 is global BPM summary when include_global_token=True
                if self.spec.include_global_token and tokens.shape[1] > 1:
                    bpm_vec = tokens[:, 0, :]
                    frame_toks = tokens[:, 1:, :]
                else:
                    bpm_vec = pooled
                    frame_toks = tokens
                aux["beat_logits"] = self.aux_heads["beat_logits"](frame_toks)
                # Predict positive BPM centered around 120 BPM via softplus
                aux["bpm_pred"] = F.softplus(self.aux_heads["bpm_reg"](bpm_vec)).squeeze(-1) * 40.0 + 40.0
            elif self.name == "harmony" and "harmony_logits" in self.aux_heads:
                aux["harmony_logits"] = self.aux_heads["harmony_logits"](tokens)
            elif self.name == "timbre" and "timbre_logits" in self.aux_heads:
                aux["timbre_logits"] = self.aux_heads["timbre_logits"](pooled)
            elif self.name == "scene" and "scene_logits" in self.aux_heads:
                aux["scene_logits"] = self.aux_heads["scene_logits"](tokens.mean(dim=1))

        return PropertyStreamOutput(
            name=self.name,
            tokens=tokens,
            token_ids=token_ids,
            pooled=pooled,
            aux=aux,
        )
