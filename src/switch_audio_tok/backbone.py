from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) for arbitrary-length audio sequences."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [T, D/2]
        cos = freqs.cos().to(dtype=dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype=dtype)[None, None, :, :]
        return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(a) * b))


class ConformerConvModule(nn.Module):
    """Depthwise separable gated convolution block (captures local acoustic patterns)."""

    def __init__(self, dim: int, kernel_size: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        self.dw = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.gn = nn.GroupNorm(num_groups=min(32, dim), num_channels=dim)
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)  # [B, D, T]
        h = F.glu(self.pw1(h), dim=1)
        h = F.silu(self.gn(self.dw(h)))
        h = self.dropout(self.pw2(h)).transpose(1, 2)
        return h


class RotaryConformerBlock(nn.Module):
    """Single Macaron-style Rotary Conformer block using FlashAttention-ready SDPA."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        conv_kernel: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        ffn_hidden = int(dim * 2.5)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, ffn_hidden, dropout=dropout)

        self.norm_attn = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.conv = ConformerConvModule(dim, kernel_size=conv_kernel, dropout=dropout)

        self.norm_ff2 = nn.LayerNorm(dim)
        self.ff2 = SwiGLU(dim, ffn_hidden, dropout=dropout)
        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))

        # Multi-Head Self-Attention with RoPE + SDPA (auto FlashAttention-2 on A6000)
        b, t, d = x.shape
        qkv = self.qkv(self.norm_attn(x)).reshape(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(b, t, d)
        x = x + self.out_proj(attn_out)

        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.final_norm(x)


class RotaryConformerBackbone(nn.Module):
    """Shared acoustic backbone running ONCE at 50 Hz for all switchable heads."""

    def __init__(
        self,
        dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 12,
        conv_kernel: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.rope = RotaryEmbedding(dim // num_heads)
        self.layers = nn.ModuleList(
            [
                RotaryConformerBlock(dim, num_heads, conv_kernel=conv_kernel, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Encode [B, T, D] -> [B, T, D]. padding_mask: True for valid frames."""
        b, t, _ = x.shape
        cos, sin = self.rope(t, device=x.device, dtype=x.dtype)
        attn_mask = None
        if padding_mask is not None:
            # Broadcast [B, 1, 1, T] boolean key mask for SDPA
            attn_mask = padding_mask[:, None, None, :]
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=attn_mask)
        return x
