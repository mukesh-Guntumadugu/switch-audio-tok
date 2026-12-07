# SwitchAudioTok: Switchable Property-Factorized Universal Audio Tokenization

> **Core Thesis:** Monolithic audio encoders (Whisper, CLAP, EnCodec, DAC, Mimi) force every downstream task through a single fixed, entangled token stream—either discarding acoustic/musical structure (BPM, chords, timbre, spatial acoustics) or flooding the LLM with hundreds of redundant tokens per second. **SwitchAudioTok** replaces monolithic audio tokenization with a **shared lightweight acoustic backbone** feeding **6 toggleable ("flip-switch"), multi-rate, property-factorized token heads** that attach to *any* frozen LLM via a thin top-layer projector.

---

## 1. Literature Review & Positioning (2024–2026)

| System | Paradigm | Strengths | Remaining Bottleneck |
| :--- | :--- | :--- | :--- |
| **Qwen2-Audio / Qwen2.5-Omni** | Whisper-large-v3 encoder + MLP projector | Strong speech & audio QA | Fixed 50 Hz (or pooled 25 Hz) stream; speech-biased; loses exact BPM, chords, timbre, and waveform fidelity. |
| **Audio Flamingo 2 / 3** | AF-CLAP / AF-Whisper + cross-attn or MLP replace-in-place | Long-context understanding (5–10 min) | Monolithic fixed stream; no way to turn off irrelevant properties (e.g., background music) to save tokens or reduce interference. |
| **EnCodec / DAC** | Multi-codebook RVQ (50–75 Hz × 8–12 layers) | Crisp waveform reconstruction | 400–900 tokens/sec; completely entangled; poorly aligned with LLM semantics. |
| **Mimi (Kyutai) / DualCodec** | 12.5–25 Hz low-frame-rate RVQ + WavLM semantic distillation | Real-time speech LLMs (1.1 kbps) | Speech-centric; struggles with polyphonic music, BPM grids, and environmental scenes. |
| **WavTokenizer / OmniCodec / EntangleCodec** | Single-codebook / unified speech+music+SFX codecs | Broader domain coverage at lower rates | Still *always-on* monolithic tokens—cannot selectively disable music/noise when only text is needed, or emit only BPM+harmony for MIR tasks. |
| **ReasoningCodec (UniAudio 2.0) / Facto** | 2-way factorization (reasoning vs. reconstruction; static vs. dynamic) | Validates disentanglement & factorization | Coarse 2-way split; does not expose user-/task-controllable property switches across speech, lyrics, BPM, harmony, timbre, and scene. |
| **MERT / Beat-This!** | Specialized MIR music & beat/downbeat models | SOTA BPM, beats, chords, instrumentation | Domain-locked; not unified with speech/SFX or packaged as an LLM-ready sparse tokenizer. |
| **SwitchAudioTok (Ours)** | **Shared backbone + 6 toggleable multi-rate FSQ property heads + universal LLM top-layer projector** | **Captures speech, prosody, BPM, harmony, timbre & scene; flipping switches OFF skips compute & cuts tokens 2×–11×; plugs into any frozen LLM** | Requires careful multi-task disentanglement & switch-dropout training (addressed below). |

---

## 2. Switchable Property Taxonomy & Multi-Rate Token Budget

Why waste 50 tokens/sec on BPM or speaker timbre when those properties change slowly? Each switch runs at its **information-theoretic natural rate** (for 24 kHz audio):

| Switch | Property Captured | Frame Rate | Tokens / 10s | Quantizer (FSQ) | Supervision / Teacher Signal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `speech` | Spoken words, phonemes, sung lyrics | **12.5 Hz** | 125 | `[8, 8, 5, 5, 5]` (16,000 codes) | Whisper-large-v3 distillation + CTC/ASR with heavy music/noise mixing |
| `prosody` | Pitch contour (F0), loudness, emotion, speaking rate | **6.25 Hz** | 62–63 | `[8, 5, 5, 5]` (1,000 codes) | F0/energy regression + emotion classification (CREMA-D / IEMOCAP / MSP) |
| `rhythm` | Beats, downbeats, meter, tempo (BPM) | **4.0 Hz** + 1 global BPM token | 41 | `[8, 5, 5, 5]` (1,000 codes) | Beat/downbeat activation + BPM regression (*Beat-This!*, Harmonix, Ballroom, GTZAN) |
| `harmony` | Key, chords, melody, polyphonic pitch | **6.25 Hz** | 62–63 | `[8, 8, 5, 5]` (1,600 codes) | MERT-v1-330M distillation + CQT chroma / chord / key labels |
| `timbre` | Speaker identity, instruments, synth texture | **Global (4 tokens/clip)** | 4 | `[8, 8, 5, 5]` (1,600 codes) | Attentive stats pooling + speaker ID (VoxCeleb) + instrument/synth tags (NSynth, OpenMIC) |
| `scene` | Environmental SFX, ambience, room acoustics | **3.125 Hz** | 31–32 | `[8, 8, 5, 5]` (1,600 codes) | CLAP / PANNs distillation + AudioSet multi-label tagging |

### Token Reduction on a 10-Second Clip (vs. Monolithic Baselines)
* **EnCodec / DAC (75 Hz × 8 RVQ):** `6,000 tokens`
* **Whisper / Qwen2-Audio (50 Hz):** `500 tokens`
* **SwitchAudioTok (`speech` only — music/noise OFF):** `126 tokens` (**4.0× fewer than Whisper**, **47× fewer than EnCodec**)
* **SwitchAudioTok (`rhythm + timbre` only):** `47 tokens` (**10.6× fewer than Whisper**)
* **SwitchAudioTok (`speech + rhythm + harmony`):** `231 tokens` (**2.2× fewer than Whisper**)
* **SwitchAudioTok (`ALL 6 ON`):** `~332 tokens` (still **34% fewer than Whisper**, while covering *every* property!)

---

## 3. Architectural Design

### 3.1 Dual-View Acoustic Frontend (`frontend.py`)
Pure log-Mel spectrograms smear sharp percussion onsets (hurting BPM) and compress upper harmonics (hurting chords/synth). Our 24 kHz frontend computes:
1. **128-bin Log-Mel Spectrogram** (50 Hz, `n_fft=1024`, `hop_length=480`)
2. **First-order Temporal Spectral Flux / Onset Delta** (`relu(mel[t] - mel[t-1])`) for crisp rhythmic transients
3. **Multi-Scale 1D Temporal Conv Stem** (kernels 3, 7, 15) fusing both views into a 50 Hz feature stream.

### 3.2 Shared Rotary Conformer Backbone (`backbone.py`)
* Runs **once** per audio clip regardless of how many switches are active.
* Combines **Rotary Positional Embeddings (RoPE)**, **Multi-Head Self-Attention**, and **Depthwise Separable Conformer Convolution** blocks.
* **Base config (for 16× A6000):** `d_model=768`, `n_layers=8`, `n_heads=12` (~85M params).

### 3.3 Sparse Switchable Property Heads + FSQ (`property_heads.py`, `quantizer.py`)
* When a switch is `OFF`, its PyTorch module is **never executed** (true conditional compute) and emits **zero tokens** (no padding overhead).
* Each active head downsamples from 50 Hz to its target rate (strided depthwise conv + SwiGLU projection, or Attentive Statistics Pooling for `timbre`).
* Quantization uses **Finite Scalar Quantization (FSQ)** (Mentzer et al., ICLR 2024):
  * Maps vectors onto a bounded integer hypercube with straight-through gradients.
  * **Zero codebook collapse**, no EMA hacks, no commitment-loss tuning, and every token has a clean discrete integer ID (`0 .. prod(levels)-1`) for storage/caching alongside its continuous vector.
* Active streams are packed as:
  `[<SPEECH>, s_1, ..., s_T, <RHYTHM>, r_1, ..., r_K, ...]`
  where each `<PROPERTY>` tag is a learned delimiter embedding.

### 3.4 Disentanglement & Completeness Losses (`losses.py`)
1. **Partial-Label Multi-Task Supervision:** Real datasets rarely have every label (e.g., LibriSpeech has text/speaker, Harmonix has beats/BPM, AudioSet has sound events). Every loss masks missing labels cleanly so heterogeneous datasets train jointly.
2. **Noise/Music-Mixed Invariance for `speech`:** During training, speech utterances are mixed with random music/SFX distractors while the `speech` head is supervised against *clean* targets—teaching it to ignore disturbance when `rhythm`/`harmony`/`scene` are flipped OFF.
3. **Cross-Property Orthogonality Loss:** Minimizes squared cosine similarity between time-aligned/pooled representations of distinct active heads so `speech` does not duplicate `timbre` or `rhythm`.
4. **Gradient Reversal Layer (GRL) Anti-Leakage:** Optional adversarial heads prevent `speech` tokens from predicting speaker/instrument identity or tempo.
5. **Information-Completeness Spectral Decoder (`decoder.py`):** When `ALL` switches are ON during Stage-1 training, a lightweight decoder reconstructs the multi-scale Mel spectrogram from the union of all 6 streams—guaranteeing zero blind spots.

### 3.5 Universal Plug-and-Play LLM Top Layer (`llm_adapter.py`)
* Attaches to **any** frozen causal LLM (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Mistral-7B`, etc.) via:
  * A **2-layer SwiGLU/GELU MLP projector** (`d_tok -> d_llm`) + optional switch-conditioned scale/shift (FiLM).
  * **Replace-in-place injection** (as in Audio Flamingo 3): replaces `<|audio|>` placeholder slots in the LLM prompt with the variable-length packed active audio tokens.
* **Switch-Dropout Training:** During Stage 2, random subsets of switches are turned OFF per example (and task-matched switches are kept ON), making the frozen LLM natively fluent with any flip-switch configuration!

---

## 4. Recommended Open-Source Datasets

| Switch | Open Datasets |
| :--- | :--- |
| `speech` | LibriSpeech (960h), GigaSpeech / Emilia, MUSDB18-HQ / JamendoLyrics (singing + lyrics) |
| `prosody` | CREMA-D, RAVDESS, MSP-Podcast / IEMOCAP, Expresso (F0/energy computed on-the-fly) |
| `rhythm` | Harmonix Set, Ballroom, GTZAN-Rhythm, FMA + *Beat-This!* pseudo-labels |
| `harmony` | GiantSteps Key, Isophonics / McGill Billboard (chords), MTG-Jamendo, MusicBench + MERT pseudo-labels |
| `timbre` | VoxCeleb / LibriSpeech speaker IDs, NSynth (synth/instrument timbre), OpenMIC-2018 |
| `scene` | AudioSet, FSD50K, ESC-50, Clotho, AudioCaps + CLAP teacher embeddings |

---

## 5. Experiment Plan on Your 2×8 RTX A6000 Cluster (16 GPUs, 768 GB VRAM)

| Phase | Goal | Trainable Params | Estimated Time (16× A6000, BF16) |
| :--- | :--- | :--- | :--- |
| **Phase 0 (Local/1-GPU)** | Run unit tests + synthetic multi-property benchmark | ~15M (tiny) | **~2 minutes** |
| **Phase 1 (Stage 1 Tokenizer)** | Train Base SwitchAudioTok on mixed Speech + Music + SFX (5k–20k hrs) | ~120M | **2–4 days** |
| **Phase 2 (Intrinsic Eval)** | Linear probing (ASR, BPM, Key, Timbre, SFX), leakage tests, token/latency Pareto curve | Frozen tokenizer | **~2 hours** |
| **Phase 3 (Stage 2 Qwen-7B & Llama-3-8B Adapters)** | Freeze tokenizer + LLM; train thin top-layer projector (+ optional LoRA) with switch-dropout | ~15M–40M | **12–24 hours per LLM** |
| **Phase 4 (Ablations)** | Compare `Switch=ALL` vs `Switch=Selective` vs `Whisper` vs `MERT` vs `EnCodec` on accuracy & tokens/sec | Eval only | **~4 hours** |

---

## 6. Key Claims & Evaluation Metrics for a Research Paper
1. **Property Coverage:** Outperforms single-domain encoders (Whisper on BPM/chords/timbre; MERT on ASR/SFX; CLAP on fine rhythm/lyrics) using one unified tokenizer.
2. **Switchable Speedup:** Flipping unnecessary switches OFF reduces audio token count by **2×–11×** and cuts LLM prefill latency proportionally with **<1% drop** (or *gain*!) on the active task.
3. **Interference Rejection:** Flipping `rhythm`/`harmony`/`scene` OFF improves noisy-speech & speech-over-music WER compared to always-on encoders.
4. **LLM-Agnostic Portability:** The exact same frozen tokenizer transfers across **Qwen2.5-7B** and **Llama-3.1-8B** with only a ~15M top-layer projector trained in <24 hours.
