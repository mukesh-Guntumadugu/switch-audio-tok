from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LossWeights, TokenizerConfig
from .tokenizer import TokenizerOutput


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


def _align_time_labels(labels: torch.Tensor, target_len: int) -> torch.Tensor:
    """Nearest-neighbor resample frame-level labels [B, T_src] or [B, T_src, C] to target_len."""
    if labels.shape[1] == target_len:
        return labels
    if labels.dim() == 2:
        x = labels.float().unsqueeze(1)
        y = F.interpolate(x, size=target_len, mode="nearest").squeeze(1)
        return y.to(dtype=labels.dtype)
    # [B, T, C]
    x = labels.float().transpose(1, 2)
    y = F.interpolate(x, size=target_len, mode="linear", align_corners=False).transpose(1, 2)
    return y.to(dtype=labels.dtype)


class SwitchAudioLoss(nn.Module):
    """Multi-property supervision + disentanglement + spectral completeness loss.

    Designed for heterogeneous real-world audio datasets where any batch item may
    only carry a subset of labels (e.g., speech dataset has speech+timbre labels
    but no BPM/chord labels; music dataset has BPM+harmony labels but no ASR).
    """

    def __init__(self, cfg: TokenizerConfig, weights: Optional[LossWeights] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.w = weights or LossWeights()

        # Optional GRL adversarial probes to prevent property leakage:
        #   - speech tokens should NOT predict speaker/instrument timbre or BPM
        #   - rhythm tokens should NOT predict speech content
        self.use_grl = cfg.use_grl
        if self.use_grl:
            self.grl_speech_to_timbre = nn.Linear(cfg.token_dim, cfg.num_timbre_classes)
            self.grl_speech_to_bpm = nn.Linear(cfg.token_dim, 1)

    def _orthogonality_loss(self, out: TokenizerOutput) -> torch.Tensor:
        """Penalize squared cosine similarity between distinct active property representations."""
        names = list(out.streams.keys())
        if len(names) < 2:
            return out.packed_tokens.new_zeros(())

        # Normalize clip-level pooled representations [B, D]
        vecs = [F.normalize(out.streams[n].pooled.float(), dim=-1) for n in names]
        total = out.packed_tokens.new_zeros((), dtype=torch.float32)
        pairs = 0
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                cos = (vecs[i] * vecs[j]).sum(dim=-1)  # [B]
                total = total + (cos ** 2).mean()
                pairs += 1
        return total / max(1, pairs)

    def forward(
        self,
        out: TokenizerOutput,
        targets: Dict[str, torch.Tensor],
        grl_lambda: float = 0.5,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = out.packed_tokens.device
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        metrics: Dict[str, float] = {}

        # 1. Speech / Lyrics supervision (frame-level CE with ignore_index=-100)
        if "speech" in out.streams and "speech_labels" in targets:
            logits = out.streams["speech"].aux["speech_logits"].float()  # [B, T, C]
            lbl = _align_time_labels(targets["speech_labels"], logits.shape[1]).long()
            if (lbl != -100).any():
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lbl.reshape(-1), ignore_index=-100)
                total_loss = total_loss + self.w.speech * loss
                metrics["loss_speech"] = float(loss.detach())

        # 2. Prosody supervision (frame-level F0/energy/rate/valence Smooth-L1)
        if "prosody" in out.streams and "prosody_targets" in targets:
            pred = out.streams["prosody"].aux["prosody_reg"].float()
            tgt = _align_time_labels(targets["prosody_targets"].float(), pred.shape[1])
            mask = targets.get("prosody_mask")
            if mask is None or mask.any():
                if mask is not None:
                    pred, tgt = pred[mask.bool()], tgt[mask.bool()]
                loss = F.smooth_l1_loss(pred, tgt)
                total_loss = total_loss + self.w.prosody * loss
                metrics["loss_prosody"] = float(loss.detach())

        # 3. Rhythm supervision (beat/downbeat BCE + global BPM Smooth-L1)
        if "rhythm" in out.streams:
            aux = out.streams["rhythm"].aux
            if "beat_targets" in targets and "beat_logits" in aux:
                logits = aux["beat_logits"].float()  # [B, T, 2]
                tgt = _align_time_labels(targets["beat_targets"].float(), logits.shape[1])
                mask = targets.get("rhythm_mask")
                if mask is None or mask.any():
                    if mask is not None:
                        logits, tgt = logits[mask.bool()], tgt[mask.bool()]
                    loss = F.binary_cross_entropy_with_logits(logits, tgt)
                    total_loss = total_loss + self.w.rhythm_beat * loss
                    metrics["loss_rhythm_beat"] = float(loss.detach())

            if "bpm_targets" in targets and "bpm_pred" in aux:
                pred_bpm = aux["bpm_pred"].float()
                tgt_bpm = targets["bpm_targets"].float()
                valid = tgt_bpm > 0
                if valid.any():
                    # Normalized BPM error (scale by 1/100 so gradient magnitude matches CE losses)
                    loss = F.smooth_l1_loss(pred_bpm[valid] / 100.0, tgt_bpm[valid] / 100.0)
                    total_loss = total_loss + self.w.rhythm_bpm * loss
                    metrics["loss_rhythm_bpm"] = float(loss.detach())
                    metrics["bpm_mae"] = float((pred_bpm[valid] - tgt_bpm[valid]).abs().mean().detach())

        # 4. Harmony / Chords / Key supervision
        if "harmony" in out.streams and "harmony_labels" in targets:
            logits = out.streams["harmony"].aux["harmony_logits"].float()
            lbl = _align_time_labels(targets["harmony_labels"], logits.shape[1]).long()
            if (lbl != -100).any():
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lbl.reshape(-1), ignore_index=-100)
                total_loss = total_loss + self.w.harmony * loss
                metrics["loss_harmony"] = float(loss.detach())

        # 5. Timbre / Speaker / Instrument supervision (clip-level)
        if "timbre" in out.streams and "timbre_labels" in targets:
            logits = out.streams["timbre"].aux["timbre_logits"].float()
            lbl = targets["timbre_labels"].long()
            if (lbl != -100).any():
                loss = F.cross_entropy(logits, lbl, ignore_index=-100)
                total_loss = total_loss + self.w.timbre * loss
                metrics["loss_timbre"] = float(loss.detach())

        # 6. Scene / Environmental Audio multi-label tagging
        if "scene" in out.streams and "scene_targets" in targets:
            logits = out.streams["scene"].aux["scene_logits"].float()
            tgt = targets["scene_targets"].float()
            mask = targets.get("scene_mask")
            if mask is None or mask.any():
                if mask is not None:
                    logits, tgt = logits[mask.bool()], tgt[mask.bool()]
                loss = F.binary_cross_entropy_with_logits(logits, tgt)
                total_loss = total_loss + self.w.scene * loss
                metrics["loss_scene"] = float(loss.detach())

        # 7. Cross-property Orthogonality Disentanglement Loss
        if self.w.orthogonality > 0 and len(out.streams) >= 2:
            ortho = self._orthogonality_loss(out)
            total_loss = total_loss + self.w.orthogonality * ortho
            metrics["loss_ortho"] = float(ortho.detach())

        # 8. GRL Anti-Leakage Loss (keeps speech clean from speaker/music bleed)
        if self.use_grl and self.w.grl_leakage > 0 and "speech" in out.streams:
            rev_speech = grad_reverse(out.streams["speech"].pooled.float(), grl_lambda)
            grl_loss = torch.zeros((), device=device, dtype=torch.float32)
            grl_terms = 0
            if "timbre_labels" in targets and (targets["timbre_labels"] != -100).any():
                grl_loss = grl_loss + F.cross_entropy(
                    self.grl_speech_to_timbre(rev_speech),
                    targets["timbre_labels"].long(),
                    ignore_index=-100,
                )
                grl_terms += 1
            if "bpm_targets" in targets and (targets["bpm_targets"] > 0).any():
                valid = targets["bpm_targets"] > 0
                pred_bpm = F.softplus(self.grl_speech_to_bpm(rev_speech[valid])).squeeze(-1) * 40.0 + 40.0
                grl_loss = grl_loss + F.smooth_l1_loss(pred_bpm / 100.0, targets["bpm_targets"][valid].float() / 100.0)
                grl_terms += 1
            if grl_terms > 0:
                grl_loss = grl_loss / grl_terms
                total_loss = total_loss + self.w.grl_leakage * grl_loss
                metrics["loss_grl"] = float(grl_loss.detach())

        # 9. Multi-scale Spectral Reconstruction Completeness Loss (when decoded)
        if out.recon_mel is not None and self.w.reconstruction > 0:
            recon = out.recon_mel.float()
            ref = out.input_mel.float()
            l1_mel = F.l1_loss(recon, ref)
            # First-order temporal delta loss preserves transients/onsets cleanly
            l1_delta = F.l1_loss(recon[:, 1:] - recon[:, :-1], ref[:, 1:] - ref[:, :-1])
            recon_loss = l1_mel + 0.5 * l1_delta
            total_loss = total_loss + self.w.reconstruction * recon_loss
            metrics["loss_recon"] = float(recon_loss.detach())

        metrics["loss_total"] = float(total_loss.detach())
        return total_loss, metrics
