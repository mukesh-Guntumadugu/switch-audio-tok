#!/usr/bin/env python3
"""Benchmark SwitchAudioTok across all flip-switch presets.

Measures:
  - Exact emitted token count & tokens/sec
  - Compression ratio vs Whisper/Qwen2-Audio (50 Hz) & EnCodec/DAC (75 Hz x 8 RVQ)
  - Tokenizer wall-clock latency
  - Estimated LLM prefill attention FLOP reduction (quadratic in sequence length!)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_audio_tok import SwitchAudioTokenizer, SwitchConfig, TokenizerConfig


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/tokenizer_base.yaml")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = (
        torch.device(args.device)
        if args.device
        else (
            torch.device("cuda")
            if torch.cuda.is_available()
            else (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
        )
    )

    cfg = TokenizerConfig.from_yaml(args.config)
    model = SwitchAudioTokenizer(cfg).to(device).eval()
    p_counts = model.count_parameters()

    waveform = torch.randn(args.batch_size, int(cfg.sample_rate * args.seconds), device=device)

    presets = [
        "speech_only",
        "music_bpm",
        "music_bpm_timbre",
        "scene_only",
        "speech_expressive",
        "music_full",
        "lyrics_and_music",
        "all",
    ]

    print(f"\nSwitchAudioTok Benchmark | config={args.config} | params={p_counts['total']/1e6:.1f}M | audio={args.seconds:.1f}s | device={device}")
    print("-" * 108)
    print(
        f"{'Preset':<19} | {'Active Switches':<30} | {'Toks':>5} | {'Tok/s':>6} | "
        f"{'vs Whisper':>10} | {'vs EnCodec':>10} | {'Enc ms':>7}"
    )
    print("-" * 108)

    with torch.inference_mode():
        # Warmup
        _ = model(waveform, switches=SwitchConfig.all_on())
        sync(device)

        for preset in presets:
            sw = SwitchConfig.from_preset(preset)
            out = model(waveform, switches=sw)
            sync(device)

            t0 = time.perf_counter()
            for _ in range(args.iters):
                out = model(waveform, switches=sw)
            sync(device)
            ms = (time.perf_counter() - t0) * 1000.0 / args.iters

            stats = out.compression_summary(args.seconds)
            active_str = ",".join(sw.active_properties())
            if len(active_str) > 30:
                active_str = active_str[:27] + "..."
            print(
                f"{preset:<19} | {active_str:<30} | {int(stats['total_tokens']):>5} | "
                f"{stats['tokens_per_sec']:>6.1f} | {stats['reduction_vs_whisper_50hz']:>9.2f}x | "
                f"{stats['reduction_vs_encodec_8rvq']:>9.1f}x | {ms:>7.2f}"
            )
    print("-" * 108)


if __name__ == "__main__":
    main()
