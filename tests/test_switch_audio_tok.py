from __future__ import annotations

from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_audio_tok import (
    AdapterConfig,
    AttachedAudioLLM,
    FiniteScalarQuantizer,
    SwitchAudioLoss,
    SwitchAudioTokenizer,
    SwitchConfig,
    TokenizerConfig,
)
from switch_audio_tok.data import SyntheticMultiPropertyAudioDataset


class _MockCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 128) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.block = torch.nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            batch_first=True,
        )
        self.proj = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, inputs_embeds, attention_mask=None, labels=None):
        t = inputs_embeds.shape[1]
        causal = torch.triu(torch.ones(t, t, device=inputs_embeds.device, dtype=torch.bool), diagonal=1)
        h = self.block(inputs_embeds, src_mask=causal)
        logits = self.proj(h)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return type("Out", (), {"loss": loss, "logits": logits})()


class TestSwitchAudioTok(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg = TokenizerConfig.from_yaml(str(ROOT / "configs/tokenizer_tiny.yaml"))
        self.tokenizer = SwitchAudioTokenizer(self.cfg)
        self.audio = torch.randn(2, self.cfg.sample_rate * 4)  # 4s @ 24kHz

    def test_switch_config_validation_and_presets(self) -> None:
        with self.assertRaises(ValueError):
            SwitchConfig(False, False, False, False, False, False)
        sw = SwitchConfig.from_preset("speech_only")
        self.assertEqual(sw.active_properties(), ["speech"])
        sw_music = SwitchConfig.from_preset("music_bpm_timbre")
        self.assertEqual(sw_music.active_properties(), ["rhythm", "timbre"])

    def test_fsq_roundtrip_and_ste_gradients(self) -> None:
        fsq = FiniteScalarQuantizer(in_dim=64, levels=(8, 5, 5, 5), out_dim=64)
        self.assertEqual(fsq.codebook_size, 1000)
        x = torch.randn(2, 16, 64, requires_grad=True)
        q_emb, ids = fsq(x)
        self.assertEqual(q_emb.shape, (2, 16, 64))
        self.assertEqual(ids.shape, (2, 16))
        self.assertTrue((ids >= 0).all() and (ids < 1000).all())

        # Reconstructing from integer IDs must match quantized embeddings exactly
        rebuilt = fsq.indices_to_embeddings(ids)
        self.assertTrue(torch.allclose(q_emb, rebuilt, atol=1e-5))

        # Straight-through gradients must flow back to input x
        q_emb.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_sparse_execution_and_zero_grad_for_off_switches(self) -> None:
        self.tokenizer.train()
        self.tokenizer.zero_grad(set_to_none=True)
        sw = SwitchConfig.from_preset("speech_only")
        out = self.tokenizer(self.audio, switches=sw, return_aux=True)

        self.assertEqual(list(out.streams.keys()), ["speech"])
        out.packed_tokens.sum().backward()

        # Active head ("speech") MUST receive gradients
        speech_grad = sum(
            p.grad.abs().sum().item()
            for p in self.tokenizer.heads["speech"].parameters()
            if p.grad is not None
        )
        self.assertGreater(speech_grad, 0.0)

        # Inactive heads ("rhythm", "harmony", "timbre", "scene", "prosody") MUST NOT execute or get grads
        for off_name in ("prosody", "rhythm", "harmony", "timbre", "scene"):
            for p in self.tokenizer.heads[off_name].parameters():
                self.assertIsNone(p.grad, f"Inactive head '{off_name}' unexpectedly received gradients!")

    def test_token_count_reduction_across_presets(self) -> None:
        self.tokenizer.eval()
        with torch.inference_mode():
            out_all = self.tokenizer(self.audio, switches=SwitchConfig.all_on())
            out_speech = self.tokenizer(self.audio, switches=SwitchConfig.from_preset("speech_only"))
            out_bpm = self.tokenizer(self.audio, switches=SwitchConfig.from_preset("music_bpm"))

        self.assertLess(out_speech.total_tokens, out_all.total_tokens)
        self.assertLess(out_bpm.total_tokens, out_speech.total_tokens)

        # Verify 4s @ 50Hz Whisper = 200 tokens -> speech_only (~51 toks) is ~4x fewer!
        stats = out_speech.compression_summary(4.0)
        self.assertGreater(stats["reduction_vs_whisper_50hz"], 3.0)

    def test_discrete_id_encode_decode_roundtrip(self) -> None:
        self.tokenizer.eval()
        sw = SwitchConfig.from_preset("lyrics_and_music")
        with torch.inference_mode():
            out = self.tokenizer(self.audio, switches=sw)
            ids = self.tokenizer.encode_to_ids(self.audio, switches=sw)
            rebuilt = self.tokenizer.decode_from_ids(ids)
        self.assertEqual(set(ids.keys()), set(sw.active_properties()))
        self.assertTrue(torch.allclose(out.packed_tokens, rebuilt, atol=1e-5))

    def test_full_and_partial_label_losses(self) -> None:
        ds = SyntheticMultiPropertyAudioDataset(
            num_samples=4,
            sample_rate=self.cfg.sample_rate,
            clip_seconds=2.0,
            num_speech_classes=self.cfg.num_speech_classes,
            num_harmony_classes=self.cfg.num_harmony_classes,
            num_timbre_classes=self.cfg.num_timbre_classes,
            num_scene_classes=self.cfg.num_scene_classes,
        )
        batch = {k: torch.stack([ds[0][k], ds[1][k]]) for k in ds[0]}
        wav = batch.pop("waveform")
        criterion = SwitchAudioLoss(self.cfg)

        # Full labels + all switches + reconstruction
        out = self.tokenizer(wav, switches=SwitchConfig.all_on(), return_aux=True, reconstruct=True)
        loss, metrics = criterion(out, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("loss_speech", metrics)
        self.assertIn("loss_rhythm_bpm", metrics)
        self.assertIn("loss_ortho", metrics)
        self.assertIn("loss_recon", metrics)
        loss.backward()

        # Partial labels (music-only sample with speech/scene missing)
        self.tokenizer.zero_grad(set_to_none=True)
        partial_targets = {
            "bpm_targets": batch["bpm_targets"],
            "harmony_labels": batch["harmony_labels"],
            "timbre_labels": torch.tensor([-100, -100]),  # masked out
        }
        out2 = self.tokenizer(wav, switches=SwitchConfig.from_preset("music_full"), return_aux=True)
        loss2, metrics2 = criterion(out2, partial_targets)
        self.assertTrue(torch.isfinite(loss2))
        self.assertNotIn("loss_timbre", metrics2)
        self.assertIn("loss_harmony", metrics2)
        loss2.backward()

    def test_universal_frozen_llm_adapter_attaches_cleanly(self) -> None:
        mock_llm = _MockCausalLM(vocab_size=256, hidden_size=128)
        adapter_cfg = AdapterConfig(
            token_dim=self.cfg.token_dim,
            llm_hidden_size=128,
            projector_hidden_dim=192,
            use_switch_film=True,
        )
        attached = AttachedAudioLLM(
            tokenizer=self.tokenizer,
            llm=mock_llm,
            adapter_cfg=adapter_cfg,
            freeze_tokenizer=True,
            freeze_llm=True,
        )

        input_ids = torch.randint(1, 255, (2, 10))
        labels = input_ids.clone()
        labels[:, :4] = -100

        res_speech = attached(self.audio, input_ids=input_ids, labels=labels, switches=SwitchConfig.from_preset("speech_only"))
        res_all = attached(self.audio, input_ids=input_ids, labels=labels, switches=SwitchConfig.all_on())

        # Fewer audio tokens injected into LLM when irrelevant switches are OFF
        self.assertLess(res_speech["num_audio_tokens"], res_all["num_audio_tokens"])
        res_speech["llm_output"].loss.backward()

        # ONLY adapter gets gradients; both tokenizer and LLM remain 100% frozen
        adapter_grad = sum(p.grad.abs().sum().item() for p in attached.adapter.parameters() if p.grad is not None)
        self.assertGreater(adapter_grad, 0.0)
        self.assertTrue(all(p.grad is None for p in attached.audio_tokenizer.parameters()))
        self.assertTrue(all(p.grad is None for p in attached.llm.parameters()))


if __name__ == "__main__":
    unittest.main()
