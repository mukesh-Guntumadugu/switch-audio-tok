from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class DualViewAudioFrontend(nn.Module):
    """Dual-view 50 Hz acoustic frontend designed to preserve *all* audio cues.

    Combines:
      1. Log-Mel spectrogram (speech formants, lyrics, harmony, scene acoustics).
      2. Positive temporal spectral flux / onset delta (sharp drum/beat transients for BPM).
      3. Multi-scale 1D temporal convolution stem (kernels 3, 7, 15) capturing both
         micro-transients and longer harmonic/phonetic context.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 480,
        n_mels: int = 128,
        out_dim: int = 768,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop_length,
            f_min=20.0,
            f_max=sample_rate / 2.0,
            n_mels=n_mels,
            power=2.0,
            center=True,
        )

        # Dual-view input channels = log_mel (n_mels) + onset_flux (n_mels) + log_energy (1)
        in_ch = 2 * n_mels + 1
        branch_dim = out_dim // 4
        rem_dim = out_dim - 2 * branch_dim

        self.branch_k3 = nn.Conv1d(in_ch, branch_dim, kernel_size=3, padding=1)
        self.branch_k7 = nn.Conv1d(in_ch, branch_dim, kernel_size=7, padding=3)
        self.branch_k15 = nn.Conv1d(in_ch, rem_dim, kernel_size=15, padding=7)

        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.SiLU()
        self.proj = nn.Linear(out_dim, out_dim)

    def extract_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return log-Mel spectrogram of shape [B, T_50hz, n_mels]."""
        if waveform.dim() == 3:
            waveform = waveform.mean(dim=1)  # downmix stereo/multi-channel to mono
        # Compute spectrogram in fp32 for numerical stability under bf16 autocast
        with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
            mel = self.mel_spec(waveform.float())  # [B, n_mels, T]
            log_mel = torch.log(mel.clamp_min(1e-6))
        return log_mel.transpose(1, 2)  # [B, T, n_mels]

    def forward(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode raw waveform [B, Samples] -> (features [B, T, out_dim], log_mel [B, T, n_mels])."""
        log_mel = self.extract_mel(waveform)  # [B, T, M]

        # Positive temporal spectral flux (highlights percussion & note onsets for BPM/rhythm)
        mel_prev = F.pad(log_mel[:, :-1, :], (0, 0, 1, 0), mode="replicate")
        onset_flux = F.relu(log_mel - mel_prev)

        # Frame-level RMS-like log energy
        frame_energy = log_mel.mean(dim=-1, keepdim=True)  # [B, T, 1]

        dual = torch.cat([log_mel, onset_flux, frame_energy], dim=-1)  # [B, T, 2M+1]
        dual = dual.to(dtype=self.branch_k3.weight.dtype).transpose(1, 2)  # [B, 2M+1, T]

        h = torch.cat(
            [self.branch_k3(dual), self.branch_k7(dual), self.branch_k15(dual)],
            dim=1,
        ).transpose(1, 2)  # [B, T, out_dim]
        h = self.proj(self.act(self.norm(h)))
        return h, log_mel
