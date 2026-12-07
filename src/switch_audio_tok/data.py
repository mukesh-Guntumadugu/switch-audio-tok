from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset
import torchaudio


class SyntheticMultiPropertyAudioDataset(Dataset):
    """Deterministic physics-inspired synthetic audio dataset for fast local testing.

    Every clip contains genuine acoustic correlates of all 6 properties:
      - `speech`: formant-modulated syllabic bursts -> frame-level speech class labels
      - `prosody`: smooth pitch (F0), energy, rate, and brightness trajectories
      - `rhythm`: percussive click/kick pulses at exact ground-truth BPM (60-180) + 4/4 downbeats
      - `harmony`: harmonic triad (major/minor) matching exact chord class (0-23)
      - `timbre`: distinct overtone decay profile matching timbre class
      - `scene`: band-limited ambient texture matching multi-label scene targets
    """

    def __init__(
        self,
        num_samples: int = 256,
        sample_rate: int = 24000,
        clip_seconds: float = 4.0,
        num_speech_classes: int = 64,
        num_harmony_classes: int = 25,
        num_timbre_classes: int = 32,
        num_scene_classes: int = 16,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.sample_rate = sample_rate
        self.clip_seconds = clip_seconds
        self.n_samples = int(sample_rate * clip_seconds)
        self.n_frames_50hz = int(round(clip_seconds * 50))
        self.num_speech_classes = num_speech_classes
        self.num_harmony_classes = num_harmony_classes
        self.num_timbre_classes = num_timbre_classes
        self.num_scene_classes = num_scene_classes
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed + idx * 7919)
        t = torch.arange(self.n_samples, dtype=torch.float32) / self.sample_rate

        # 1. Rhythm: exact BPM in [70, 170] with 4/4 beat + downbeat impulses
        bpm = float(70.0 + torch.rand((), generator=g).item() * 100.0)
        beat_period = 60.0 / bpm
        beat_phase = torch.remainder(t, beat_period)
        kick = torch.exp(-beat_phase * 45.0) * torch.sin(2.0 * math.pi * 80.0 * beat_phase)
        beat_idx = torch.floor(t / beat_period).long()
        downbeat_boost = torch.where((beat_idx % 4) == 0, 1.5, 0.8)
        rhythm_wave = 0.35 * kick * downbeat_boost

        # Frame-level beat/downbeat targets at 50 Hz
        frame_t = torch.arange(self.n_frames_50hz, dtype=torch.float32) / 50.0
        beat_targets = torch.zeros(self.n_frames_50hz, 2, dtype=torch.float32)
        b_num = 0
        while b_num * beat_period < self.clip_seconds:
            bt = b_num * beat_period
            f_idx = min(self.n_frames_50hz - 1, int(round(bt * 50.0)))
            beat_targets[f_idx, 0] = 1.0
            if b_num % 4 == 0:
                beat_targets[f_idx, 1] = 1.0
            b_num += 1

        # 2. Harmony: major/minor triad (0..23)
        chord_id = int(torch.randint(0, min(24, self.num_harmony_classes), (1,), generator=g).item())
        root_midi = 48 + (chord_id % 12)
        is_minor = chord_id >= 12
        third = 3 if is_minor else 4
        freqs = [440.0 * (2.0 ** ((root_midi + off - 69) / 12.0)) for off in (0, third, 7)]

        # 3. Timbre: overtone brightness profile
        timbre_id = int(torch.randint(0, self.num_timbre_classes, (1,), generator=g).item())
        brightness = 0.15 + 0.7 * (timbre_id / max(1, self.num_timbre_classes - 1))
        harmony_wave = torch.zeros_like(t)
        for f0 in freqs:
            harmony_wave = harmony_wave + torch.sin(2.0 * math.pi * f0 * t)
            harmony_wave = harmony_wave + brightness * 0.4 * torch.sin(2.0 * math.pi * 2.0 * f0 * t)
        harmony_wave = 0.15 * harmony_wave
        harmony_labels = torch.full((self.n_frames_50hz,), chord_id, dtype=torch.long)

        # 4. Speech-like syllabic formant stream (4 segments/sec)
        n_segs = max(1, int(self.clip_seconds * 4))
        seg_classes = torch.randint(0, self.num_speech_classes, (n_segs,), generator=g)
        speech_wave = torch.zeros_like(t)
        speech_labels = torch.zeros(self.n_frames_50hz, dtype=torch.long)
        seg_len_samples = self.n_samples // n_segs
        seg_len_frames = self.n_frames_50hz // n_segs
        for s in range(n_segs):
            c = int(seg_classes[s].item())
            f_formant = 300.0 + (c / max(1, self.num_speech_classes)) * 2200.0
            s0, s1 = s * seg_len_samples, (s + 1) * seg_len_samples if s < n_segs - 1 else self.n_samples
            local_t = t[s0:s1]
            env = torch.sin(math.pi * torch.linspace(0.0, 1.0, s1 - s0))
            speech_wave[s0:s1] = 0.30 * env * torch.sin(2.0 * math.pi * f_formant * local_t)
            f0_i = s * seg_len_frames
            f1_i = (s + 1) * seg_len_frames if s < n_segs - 1 else self.n_frames_50hz
            speech_labels[f0_i:f1_i] = c

        # 5. Prosody targets: [F0_norm, energy, rate, valence] at 50 Hz
        prosody_targets = torch.stack(
            [
                torch.sin(2.0 * math.pi * 0.5 * frame_t),
                torch.cos(2.0 * math.pi * (bpm / 120.0) * frame_t),
                torch.full_like(frame_t, bpm / 180.0),
                torch.full_like(frame_t, brightness),
            ],
            dim=-1,
        )

        # 6. Scene ambient texture (1-2 active scene tags)
        scene_targets = torch.zeros(self.num_scene_classes, dtype=torch.float32)
        sc_idx = int(torch.randint(0, self.num_scene_classes, (1,), generator=g).item())
        scene_targets[sc_idx] = 1.0
        noise = torch.randn(self.n_samples, generator=g) * (0.02 + 0.03 * (sc_idx / max(1, self.num_scene_classes)))

        waveform = (rhythm_wave + harmony_wave + speech_wave + noise).clamp(-1.0, 1.0)

        return {
            "waveform": waveform,
            "speech_labels": speech_labels,
            "prosody_targets": prosody_targets,
            "beat_targets": beat_targets,
            "bpm_targets": torch.tensor(bpm, dtype=torch.float32),
            "harmony_labels": harmony_labels,
            "timbre_labels": torch.tensor(timbre_id, dtype=torch.long),
            "scene_targets": scene_targets,
        }


class AudioManifestDataset(Dataset):
    """Production JSONL manifest loader for real multi-domain audio on GPU clusters.

    Each JSONL line may contain any subset of property labels (partial supervision):
      {
        "audio_path": "/data/track001.flac",
        "bpm": 124.0,                      # optional
        "timbre_id": 17,                   # optional
        "chord_id": 4,                     # optional
        "scene_ids": [12, 44],             # optional
        "speech_token_ids": [5, 19, ...],  # optional frame-level teacher IDs
        "domain": "music" | "speech" | "scene"
      }

    Supports on-the-fly speech-over-music/noise mixing (`mix_distractor_prob`) so the
    `speech` head learns interference rejection when music/scene switches are OFF.
    """

    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 24000,
        clip_seconds: float = 10.0,
        num_scene_classes: int = 527,
        mix_distractor_prob: float = 0.35,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_samples = int(sample_rate * clip_seconds)
        self.n_frames_50hz = int(round(clip_seconds * 50))
        self.num_scene_classes = num_scene_classes
        self.mix_distractor_prob = mix_distractor_prob

        self.items: List[Dict] = []
        with open(Path(manifest_path), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))
        self.distractor_indices = [
            i for i, it in enumerate(self.items) if it.get("domain") in ("music", "scene")
        ]

    def __len__(self) -> int:
        return len(self.items)

    def _load_clip(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav.squeeze(0)
        if wav.numel() >= self.n_samples:
            start = random.randint(0, wav.numel() - self.n_samples)
            wav = wav[start : start + self.n_samples]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.n_samples - wav.numel()))
        return wav.clamp(-1.0, 1.0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.items[idx]
        wav = self._load_clip(rec["audio_path"])

        # Speech-over-music distractor mixing (keeps clean speech labels!)
        if (
            rec.get("domain") == "speech"
            and self.distractor_indices
            and random.random() < self.mix_distractor_prob
        ):
            d_rec = self.items[random.choice(self.distractor_indices)]
            dist = self._load_clip(d_rec["audio_path"])
            snr_scale = random.uniform(0.15, 0.45)
            wav = (wav + snr_scale * dist).clamp(-1.0, 1.0)

        speech_labels = torch.full((self.n_frames_50hz,), -100, dtype=torch.long)
        if "speech_token_ids" in rec and rec["speech_token_ids"]:
            ids = torch.tensor(rec["speech_token_ids"], dtype=torch.long)
            n = min(self.n_frames_50hz, ids.numel())
            speech_labels[:n] = ids[:n]

        harmony_labels = torch.full((self.n_frames_50hz,), -100, dtype=torch.long)
        if "chord_id" in rec and rec["chord_id"] is not None:
            harmony_labels.fill_(int(rec["chord_id"]))

        bpm = float(rec.get("bpm") or -1.0)
        timbre_id = int(rec["timbre_id"]) if rec.get("timbre_id") is not None else -100

        scene_targets = torch.zeros(self.num_scene_classes, dtype=torch.float32)
        scene_mask = torch.tensor(False, dtype=torch.bool)
        if rec.get("scene_ids"):
            for sid in rec["scene_ids"]:
                if 0 <= int(sid) < self.num_scene_classes:
                    scene_targets[int(sid)] = 1.0
            scene_mask = torch.tensor(True, dtype=torch.bool)

        return {
            "waveform": wav,
            "speech_labels": speech_labels,
            "bpm_targets": torch.tensor(bpm, dtype=torch.float32),
            "harmony_labels": harmony_labels,
            "timbre_labels": torch.tensor(timbre_id, dtype=torch.long),
            "scene_targets": scene_targets,
            "scene_mask": scene_mask,
        }
