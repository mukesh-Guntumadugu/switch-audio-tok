from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn

from .config import AdapterConfig, PROPERTY_NAMES, SwitchConfig
from .tokenizer import SwitchAudioTokenizer, TokenizerOutput


class UniversalAudioLLMAdapter(nn.Module):
    """Thin top-layer projector attaching SwitchAudioTok to ANY frozen LLM.

    Maps variable-length packed active audio tokens `[B, T_active, token_dim]`
    into `llm_hidden_size` (e.g. 3584 for Qwen2.5-7B, 4096 for Llama-3.1-8B).
    Optional Switch-FiLM conditions the projection on the active flip-switch mask.
    """

    def __init__(self, cfg: AdapterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        num_switches = len(PROPERTY_NAMES)

        self.in_norm = nn.LayerNorm(cfg.token_dim)
        self.film = (
            nn.Sequential(
                nn.Linear(num_switches, cfg.token_dim * 2),
                nn.SiLU(),
                nn.Linear(cfg.token_dim * 2, cfg.token_dim * 2),
            )
            if cfg.use_switch_film
            else None
        )
        self.projector = nn.Sequential(
            nn.Linear(cfg.token_dim, cfg.projector_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.projector_hidden_dim, cfg.llm_hidden_size),
        )
        # Learnable audio boundary tokens (<AUDIO_START>, <AUDIO_END>) in LLM space
        self.audio_bos = nn.Parameter(torch.randn(1, 1, cfg.llm_hidden_size) * 0.02)
        self.audio_eos = nn.Parameter(torch.randn(1, 1, cfg.llm_hidden_size) * 0.02)

    def forward(
        self,
        packed_tokens: torch.Tensor,
        switch_mask: Optional[torch.Tensor] = None,
        add_boundary_tokens: bool = True,
    ) -> torch.Tensor:
        """Project `[B, T_active, token_dim]` -> `[B, T_active (+2), llm_hidden_size]`."""
        x = self.in_norm(packed_tokens)
        if self.film is not None and switch_mask is not None:
            gamma, beta = self.film(switch_mask.to(dtype=x.dtype)).chunk(2, dim=-1)
            x = x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

        proj = self.projector(x)
        if add_boundary_tokens:
            bsz = proj.shape[0]
            bos = self.audio_bos.expand(bsz, 1, -1).to(dtype=proj.dtype)
            eos = self.audio_eos.expand(bsz, 1, -1).to(dtype=proj.dtype)
            proj = torch.cat([bos, proj, eos], dim=1)
        return proj


class AttachedAudioLLM(nn.Module):
    """Plug-and-play wrapper attaching a frozen SwitchAudioTokenizer to ANY frozen LLM.

    Trains ONLY `self.adapter` (and optionally LoRA weights if applied to `self.llm`).
    Supports prefix injection: `[audio_embeds | text_embeds]` with matching attention
    masks and ignored audio positions (`-100`) in causal LM labels.
    """

    def __init__(
        self,
        tokenizer: SwitchAudioTokenizer,
        llm: nn.Module,
        adapter_cfg: AdapterConfig,
        freeze_tokenizer: bool = True,
        freeze_llm: bool = True,
    ) -> None:
        super().__init__()
        self.audio_tokenizer = tokenizer
        self.llm = llm
        self.adapter = UniversalAudioLLMAdapter(adapter_cfg)

        if freeze_tokenizer:
            for p in self.audio_tokenizer.parameters():
                p.requires_grad = False
            self.audio_tokenizer.eval()

        if freeze_llm:
            for p in self.llm.parameters():
                p.requires_grad = False
            self.llm.eval()

    def _get_text_embed_layer(self) -> nn.Module:
        if hasattr(self.llm, "get_input_embeddings"):
            return self.llm.get_input_embeddings()
        if hasattr(self.llm, "embed_tokens"):
            return self.llm.embed_tokens
        raise AttributeError("LLM must expose get_input_embeddings() or embed_tokens.")

    def encode_audio_for_llm(
        self,
        waveform: torch.Tensor,
        switches: Optional[SwitchConfig] = None,
    ) -> Tuple[torch.Tensor, TokenizerOutput]:
        tok_ctx = (
            torch.no_grad()
            if not any(p.requires_grad for p in self.audio_tokenizer.parameters())
            else torch.enable_grad()
        )
        with tok_ctx:
            tok_out = self.audio_tokenizer(waveform, switches=switches, return_aux=False, reconstruct=False)
        audio_embeds = self.adapter(tok_out.packed_tokens, switch_mask=tok_out.switch_mask)
        return audio_embeds, tok_out

    def forward(
        self,
        waveform: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        switches: Optional[SwitchConfig] = None,
    ) -> Dict[str, Any]:
        """Inject switch-selected audio tokens in front of text prompt for any causal LM."""
        audio_embeds, tok_out = self.encode_audio_for_llm(waveform, switches=switches)
        bsz, n_audio, _ = audio_embeds.shape

        embed_layer = self._get_text_embed_layer()
        text_embeds = embed_layer(input_ids)
        audio_embeds = audio_embeds.to(dtype=text_embeds.dtype)

        inputs_embeds = torch.cat([audio_embeds, text_embeds], dim=1)

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        audio_mask = torch.ones((bsz, n_audio), device=attention_mask.device, dtype=attention_mask.dtype)
        full_attention_mask = torch.cat([audio_mask, attention_mask], dim=1)

        full_labels = None
        if labels is not None:
            ignore_audio = torch.full((bsz, n_audio), -100, device=labels.device, dtype=labels.dtype)
            full_labels = torch.cat([ignore_audio, labels], dim=1)

        llm_out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            labels=full_labels,
        )
        return {
            "llm_output": llm_out,
            "tokenizer_output": tok_out,
            "num_audio_tokens": n_audio,
        }

    def trainable_parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        adapter_params = sum(p.numel() for p in self.adapter.parameters())
        return {
            "total_params": total,
            "trainable_params": trainable,
            "adapter_params": adapter_params,
            "trainable_pct": round(100.0 * trainable / max(1, total), 4),
        }
