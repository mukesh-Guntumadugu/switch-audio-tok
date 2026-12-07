#!/usr/bin/env python3
"""Stage 2 Trainer: Attach Frozen SwitchAudioTok -> ANY Frozen Causal LLM via Thin Top Layer.

Trains ONLY the lightweight UniversalAudioLLMAdapter (typically ~15M params, <0.2% of an 8B LLM)
with random switch-dropout so the frozen LLM works seamlessly with any combination of
active audio property switches (e.g., speech_only, music_bpm, lyrics_and_music, all).

Examples:
  # Fast local dry-run with a tiny mock causal LM (no HF download needed)
  python scripts/train_llm_adapter.py --dry-run --tokenizer-config configs/tokenizer_tiny.yaml

  # Production run attaching to Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct on A6000s
  python scripts/train_llm_adapter.py \
      --tokenizer-config configs/tokenizer_base.yaml \
      --tokenizer-ckpt checkpoints/tokenizer_base/tokenizer_step_100000.pt \
      --llm-name Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_audio_tok import (
    AdapterConfig,
    AttachedAudioLLM,
    SwitchAudioTokenizer,
    SwitchConfig,
    TokenizerConfig,
)
from switch_audio_tok.data import SyntheticMultiPropertyAudioDataset


class TinyDryRunCausalLM(nn.Module):
    """Minimal frozen causal LM for verifying Stage-2 adapter mechanics locally."""

    def __init__(self, vocab_size: int = 1024, hidden_size: int = 256) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            batch_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(self, inputs_embeds: torch.Tensor, attention_mask=None, labels=None):
        t = inputs_embeds.shape[1]
        causal = torch.triu(torch.ones(t, t, device=inputs_embeds.device, dtype=torch.bool), diagonal=1)
        h = self.blocks(inputs_embeds, mask=causal)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return type("LMOut", (), {"loss": loss, "logits": logits})()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-config", type=str, required=True)
    parser.add_argument("--tokenizer-ckpt", type=str, default=None)
    parser.add_argument("--llm-name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dry-run", action="store_true", help="Use TinyDryRunCausalLM without HF download")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output-dir", type=str, default="checkpoints/llm_adapter")
    args = parser.parse_args()

    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    )

    tok_cfg = TokenizerConfig.from_yaml(args.tokenizer_config)
    audio_tok = SwitchAudioTokenizer(tok_cfg)
    if args.tokenizer_ckpt:
        ckpt = torch.load(args.tokenizer_ckpt, map_location="cpu", weights_only=True)
        audio_tok.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"Loaded pretrained SwitchAudioTokenizer from {args.tokenizer_ckpt}")

    if args.dry_run:
        llm = TinyDryRunCausalLM(vocab_size=1024, hidden_size=256)
        llm_hidden = 256
        vocab_size = 1024
    else:
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        llm = AutoModelForCausalLM.from_pretrained(args.llm_name, torch_dtype=dtype)
        llm_hidden = int(llm.config.hidden_size)
        vocab_size = int(llm.config.vocab_size)

    adapter_cfg = AdapterConfig(
        token_dim=tok_cfg.token_dim,
        llm_hidden_size=llm_hidden,
        projector_hidden_dim=min(2048, llm_hidden),
        use_switch_film=True,
    )
    attached = AttachedAudioLLM(
        tokenizer=audio_tok,
        llm=llm,
        adapter_cfg=adapter_cfg,
        freeze_tokenizer=True,
        freeze_llm=True,
    ).to(device)

    summary = attached.trainable_parameter_summary()
    print(f"[Stage 2 Universal LLM Adapter] device={device}")
    print(f"  Params: total={summary['total_params']/1e6:.2f}M | trainable={summary['trainable_params']/1e6:.2f}M ({summary['trainable_pct']}%)")

    dataset = SyntheticMultiPropertyAudioDataset(
        num_samples=max(64, args.steps * args.batch_size),
        sample_rate=tok_cfg.sample_rate,
        clip_seconds=4.0,
        num_speech_classes=tok_cfg.num_speech_classes,
        num_harmony_classes=tok_cfg.num_harmony_classes,
        num_timbre_classes=tok_cfg.num_timbre_classes,
        num_scene_classes=tok_cfg.num_scene_classes,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(
        [p for p in attached.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    presets = ["speech_only", "music_bpm", "music_bpm_timbre", "lyrics_and_music", "scene_only", "all"]
    rng = random.Random(42)
    t0 = time.perf_counter()

    attached.adapter.train()
    data_iter = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        waveform = batch["waveform"].to(device)
        # Switch-dropout: randomly train on different flip-switch presets every step
        preset = rng.choice(presets)
        switches = SwitchConfig.from_preset(preset)

        # Synthetic prompt + target token IDs (replace with tokenized QA pairs in production)
        bsz = waveform.shape[0]
        input_ids = torch.randint(10, min(500, vocab_size), (bsz, 16), device=device)
        labels = input_ids.clone()
        labels[:, :6] = -100  # mask prompt tokens, supervise only answer tokens

        optimizer.zero_grad(set_to_none=True)
        res = attached(waveform=waveform, input_ids=input_ids, labels=labels, switches=switches)
        loss = res["llm_output"].loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(attached.adapter.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 5 == 0 or step == args.steps:
            print(
                f"step={step}/{args.steps} | preset={preset:<17} | "
                f"audio_toks={res['num_audio_tokens']:<4} | loss={loss.item():.4f} | "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "universal_audio_adapter.pt"
    torch.save(
        {
            "adapter_config": adapter_cfg.__dict__,
            "adapter_state_dict": attached.adapter.state_dict(),
        },
        save_path,
    )
    print(f"Saved thin universal top-layer adapter -> {save_path}")


if __name__ == "__main__":
    main()
