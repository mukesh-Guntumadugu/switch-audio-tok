from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import torch
import torch.nn as nn

from .backbone import RotaryConformerBackbone
from .config import PROPERTY_NAMES, SwitchConfig, TokenizerConfig
from .decoder import SpectralReconstructionDecoder
from .frontend import DualViewAudioFrontend
from .property_heads import PropertyStreamHead, PropertyStreamOutput


@dataclass
class TokenizerOutput:
    """Packed and factorized outputs from SwitchAudioTokenizer."""

    packed_tokens: torch.Tensor                        # [B, T_total, token_dim] (ONLY active switches!)
    switch_mask: torch.Tensor                          # [B, 6] binary mask of active switches
    active_properties: List[str]                       # ordered list of active property names
    streams: Dict[str, PropertyStreamOutput]           # per-property outputs & discrete FSQ IDs
    token_counts: Dict[str, int]                       # per-property token count (excluding tag)
    total_tokens: int                                  # packed length including property tag tokens
    input_mel: torch.Tensor                            # [B, T_50, n_mels]
    recon_mel: Optional[torch.Tensor] = None           # [B, T_50, n_mels] if decoded

    def compression_summary(self, duration_sec: float) -> Dict[str, float]:
        whisper_50hz = max(1.0, duration_sec * 50.0)
        encodec_75hz_8rvq = max(1.0, duration_sec * 75.0 * 8.0)
        tps = self.total_tokens / max(duration_sec, 1e-6)
        return {
            "total_tokens": float(self.total_tokens),
            "tokens_per_sec": round(tps, 2),
            "reduction_vs_whisper_50hz": round(whisper_50hz / max(1, self.total_tokens), 2),
            "reduction_vs_encodec_8rvq": round(encodec_75hz_8rvq / max(1, self.total_tokens), 2),
        }


class SwitchAudioTokenizer(nn.Module):
    """Switchable Property-Factorized Universal Audio Tokenizer.

    Runs a shared 50 Hz Dual-View + Rotary Conformer backbone ONCE, then sparsely
    executes ONLY the property heads flipped ON in `SwitchConfig`. Turned-off
    properties incur zero head compute and emit zero tokens (no padding overhead).
    """

    def __init__(self, cfg: TokenizerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.frontend = DualViewAudioFrontend(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            out_dim=cfg.backbone_dim,
        )
        self.backbone = RotaryConformerBackbone(
            dim=cfg.backbone_dim,
            num_layers=cfg.backbone_layers,
            num_heads=cfg.backbone_heads,
            conv_kernel=cfg.backbone_conv_kernel,
            dropout=cfg.dropout,
        )

        aux_cfg = {
            "num_speech_classes": cfg.num_speech_classes,
            "num_prosody_dims": cfg.num_prosody_dims,
            "num_harmony_classes": cfg.num_harmony_classes,
            "num_timbre_classes": cfg.num_timbre_classes,
            "num_scene_classes": cfg.num_scene_classes,
        }

        self.heads = nn.ModuleDict(
            {
                name: PropertyStreamHead(
                    name=name,
                    backbone_dim=cfg.backbone_dim,
                    token_dim=cfg.token_dim,
                    spec=cfg.head_specs[name],
                    use_fsq=cfg.use_fsq,
                    dropout=cfg.dropout,
                    aux_config=aux_cfg,
                )
                for name in PROPERTY_NAMES
            }
        )

        # Learned delimiter tag embedding prepended before each active property stream
        # so any downstream LLM unambiguously identifies active properties without padding.
        self.property_tags = nn.ParameterDict(
            {
                name: nn.Parameter(torch.randn(1, 1, cfg.token_dim) * 0.02)
                for name in PROPERTY_NAMES
            }
        )

        self.decoder = (
            SpectralReconstructionDecoder(
                token_dim=cfg.token_dim,
                hidden_dim=min(512, cfg.backbone_dim),
                n_mels=cfg.n_mels,
            )
            if cfg.use_recon_decoder
            else None
        )

    def count_parameters(self) -> Dict[str, int]:
        def _n(m: Optional[nn.Module]) -> int:
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        counts = {
            "frontend": _n(self.frontend),
            "backbone": _n(self.backbone),
            "heads_total": _n(self.heads),
            "decoder": _n(self.decoder),
            "total": _n(self),
        }
        for name in PROPERTY_NAMES:
            counts[f"head_{name}"] = _n(self.heads[name])
        return counts

    def forward(
        self,
        waveform: torch.Tensor,
        switches: Optional[SwitchConfig] = None,
        return_aux: bool = False,
        reconstruct: bool = False,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> TokenizerOutput:
        """Tokenize raw 24 kHz audio [B, Samples] using only properties enabled in `switches`."""
        switches = switches or SwitchConfig.all_on()
        active = switches.active_properties()

        # 1. Shared frontend + backbone execute ONCE
        feat_50hz, log_mel = self.frontend(waveform)
        backbone_out = self.backbone(feat_50hz, padding_mask=padding_mask)
        bsz = backbone_out.shape[0]

        # 2. Sparsely execute ONLY active property heads (zero compute for OFF switches!)
        streams: Dict[str, PropertyStreamOutput] = {}
        packed_parts: List[torch.Tensor] = []
        token_counts: Dict[str, int] = {}

        for name in active:
            stream_out = self.heads[name](backbone_out, return_aux=return_aux)
            streams[name] = stream_out
            token_counts[name] = int(stream_out.tokens.shape[1])

            tag = self.property_tags[name].expand(bsz, 1, -1).to(dtype=stream_out.tokens.dtype)
            packed_parts.append(tag)
            packed_parts.append(stream_out.tokens)

        packed_tokens = torch.cat(packed_parts, dim=1)  # [B, T_total, token_dim]
        switch_mask = torch.tensor(
            switches.as_mask_list(),
            device=waveform.device,
            dtype=packed_tokens.dtype,
        ).unsqueeze(0).expand(bsz, -1)

        recon_mel = None
        if reconstruct and self.decoder is not None:
            recon_mel = self.decoder(streams, target_frames=log_mel.shape[1])

        return TokenizerOutput(
            packed_tokens=packed_tokens,
            switch_mask=switch_mask,
            active_properties=active,
            streams=streams,
            token_counts=token_counts,
            total_tokens=int(packed_tokens.shape[1]),
            input_mel=log_mel,
            recon_mel=recon_mel,
        )

    @torch.inference_mode()
    def encode_to_ids(
        self,
        waveform: torch.Tensor,
        switches: Optional[SwitchConfig] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compact discrete FSQ storage format: returns `{property_name: int64_ids [B, T_prop]}`."""
        if not self.cfg.use_fsq:
            raise RuntimeError("encode_to_ids requires use_fsq=True.")
        out = self.forward(waveform, switches=switches, return_aux=False, reconstruct=False)
        return {
            name: stream.token_ids
            for name, stream in out.streams.items()
            if stream.token_ids is not None
        }

    def decode_from_ids(self, id_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Re-hydrate packed embeddings directly from stored discrete FSQ integer IDs."""
        if not self.cfg.use_fsq:
            raise RuntimeError("decode_from_ids requires use_fsq=True.")
        parts: List[torch.Tensor] = []
        for name in PROPERTY_NAMES:
            if name not in id_dict:
                continue
            ids = id_dict[name]
            head: PropertyStreamHead = self.heads[name]
            assert head.quantizer is not None
            emb = head.post_norm(head.quantizer.indices_to_embeddings(ids))
            tag = self.property_tags[name].expand(ids.shape[0], 1, -1).to(dtype=emb.dtype)
            parts.append(tag)
            parts.append(emb)
        if not parts:
            raise ValueError("id_dict must contain at least one valid property name.")
        return torch.cat(parts, dim=1)
