# SwitchAudioTok

**Switchable Property-Factorized Universal Audio Tokenization for Any Frozen LLM**

Instead of pretraining yet another monolithic Audio-LLM from scratch, **SwitchAudioTok** attacks the audio tokenization bottleneck directly:
1. A **shared lightweight acoustic backbone** (Dual-View Log-Mel + Spectral Flux + Rotary Conformer) runs **once** at 50 Hz.
2. **6 independent, toggleable ("flip-switch") property heads** run **sparsely**—each at its own natural token rate with **Finite Scalar Quantization (FSQ)**:
   * `speech` (12.5 Hz) — spoken words & lyrics (trained to reject background music/noise)
   * `prosody` (6.25 Hz) — F0 pitch contour, loudness, emotion, speaking rate
   * `rhythm` (4.17 Hz + 1 global BPM token) — beats, downbeats, meter, tempo (BPM)
   * `harmony` (6.25 Hz) — chords, key, melody, harmonic structure
   * `timbre` (4 global tokens/clip) — speaker identity, instruments, synth texture
   * `scene` (3.125 Hz) — environmental SFX, ambience, room acoustics
3. **Zero wasted tokens:** Turning a switch `OFF` skips executing that head completely and emits **zero tokens** (no padding). Active streams are packed with tiny learned property tags (`[SPEECH]`, `[BPM]`, etc.).
4. **Universal top-layer attachment:** Plugs into **any frozen causal LLM** (Qwen2.5-7B, Llama-3.1-8B, Mistral, etc.) via a thin ~15M parameter Switch-FiLM MLP projector trained with switch-dropout.

See [RESEARCH_BLUEPRINT.md](RESEARCH_BLUEPRINT.md) for the full 2024–2026 literature survey, mathematical formulation, datasets, and 2×8 RTX A6000 experiment roadmap.

---

## Quickstart (Python API)

```python
import torch
from switch_audio_tok import SwitchAudioTokenizer, SwitchConfig, TokenizerConfig

cfg = TokenizerConfig.from_yaml("configs/tokenizer_base.yaml")
tokenizer = SwitchAudioTokenizer(cfg).eval()

audio = torch.randn(1, 24000 * 10)  # 10 seconds @ 24 kHz

# 1. Need ONLY speech/text (music & disturbance switched OFF) -> ~126 tokens (4x fewer than Whisper!)
out_speech = tokenizer(audio, switches=SwitchConfig.from_preset("speech_only"))

# 2. Need lyrics + BPM + chords + synth timbre -> ~235 tokens
out_music = tokenizer(audio, switches=SwitchConfig(
    speech=True, prosody=False, rhythm=True, harmony=True, timbre=True, scene=False
))

# 3. Need discrete FSQ integer IDs for ultra-compact storage
ids = tokenizer.encode_to_ids(audio, switches=SwitchConfig.from_preset("music_bpm_timbre"))
# -> {"rhythm": Tensor[1, 43], "timbre": Tensor[1, 4]}
```

---

## Run Locally (Tests, Benchmark & Smoke Training)

```bash
# 1. Run full unit + gradient isolation + end-to-end tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Benchmark token reduction & latency across all flip-switch presets
python3 scripts/benchmark_switches.py --config configs/tokenizer_base.yaml --seconds 10

# 3. Stage 1 smoke training on built-in synthetic multi-property audio
python3 scripts/train_tokenizer.py --config configs/tokenizer_tiny.yaml --synthetic --max-steps 30

# 4. Stage 2 dry-run attaching frozen SwitchAudioTok -> frozen causal LM via thin top layer
python3 scripts/train_llm_adapter.py --tokenizer-config configs/tokenizer_tiny.yaml --dry-run --steps 15
```

---

## Launch on Your 2-Node × 8 RTX A6000 Cluster (16 GPUs, 768 GB VRAM)

```bash
# Node 0 (master):
NODE_RANK=0 MASTER_ADDR=<node0_ip> MANIFEST=/data/audio_manifest.jsonl \
  bash scripts/launch_2node_a6000.sh

# Node 1 (worker):
NODE_RANK=1 MASTER_ADDR=<node0_ip> MANIFEST=/data/audio_manifest.jsonl \
  bash scripts/launch_2node_a6000.sh
```
