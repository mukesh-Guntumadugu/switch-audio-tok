from __future__ import annotations

from dataclasses import asdict, dataclass, field
import random
from typing import Dict, List, Sequence, Tuple
import yaml


PROPERTY_NAMES: Tuple[str, ...] = (
    "speech",
    "prosody",
    "rhythm",
    "harmony",
    "timbre",
    "scene",
)


@dataclass(frozen=True)
class SwitchConfig:
    """Flip-switch configuration controlling which audio properties are tokenized.

    Turning a switch OFF skips executing that property head completely and emits
    zero tokens for it (no zero-padding overhead).
    """

    speech: bool = True
    prosody: bool = True
    rhythm: bool = True
    harmony: bool = True
    timbre: bool = True
    scene: bool = True

    def __post_init__(self) -> None:
        if not any(self.as_dict().values()):
            raise ValueError("At least one audio property switch must be enabled.")

    def as_dict(self) -> Dict[str, bool]:
        return {name: bool(getattr(self, name)) for name in PROPERTY_NAMES}

    def active_properties(self) -> List[str]:
        return [name for name in PROPERTY_NAMES if getattr(self, name)]

    def as_mask_list(self) -> List[float]:
        return [1.0 if getattr(self, name) else 0.0 for name in PROPERTY_NAMES]

    @classmethod
    def all_on(cls) -> "SwitchConfig":
        return cls(True, True, True, True, True, True)

    @classmethod
    def from_active(cls, active: Sequence[str]) -> "SwitchConfig":
        unknown = set(active) - set(PROPERTY_NAMES)
        if unknown:
            raise ValueError(f"Unknown property switches: {sorted(unknown)}")
        flags = {name: (name in active) for name in PROPERTY_NAMES}
        return cls(**flags)

    @classmethod
    def from_preset(cls, preset: str) -> "SwitchConfig":
        presets = {
            "all": cls.all_on(),
            "speech_only": cls(speech=True, prosody=False, rhythm=False, harmony=False, timbre=False, scene=False),
            "speech_expressive": cls(speech=True, prosody=True, rhythm=False, harmony=False, timbre=True, scene=False),
            "music_bpm": cls(speech=False, prosody=False, rhythm=True, harmony=False, timbre=False, scene=False),
            "music_bpm_timbre": cls(speech=False, prosody=False, rhythm=True, harmony=False, timbre=True, scene=False),
            "music_full": cls(speech=False, prosody=False, rhythm=True, harmony=True, timbre=True, scene=False),
            "lyrics_and_music": cls(speech=True, prosody=False, rhythm=True, harmony=True, timbre=True, scene=False),
            "scene_only": cls(speech=False, prosody=False, rhythm=False, harmony=False, timbre=False, scene=True),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Available: {sorted(presets)}")
        return presets[preset]

    @classmethod
    def sample_random(
        cls,
        keep_prob: float = 0.65,
        required: Sequence[str] = (),
        rng: random.Random | None = None,
    ) -> "SwitchConfig":
        r = rng or random
        flags = {
            name: (name in required) or (r.random() < keep_prob)
            for name in PROPERTY_NAMES
        }
        if not any(flags.values()):
            chosen = r.choice(PROPERTY_NAMES)
            flags[chosen] = True
        return cls(**flags)


@dataclass
class PropertyHeadSpec:
    """Rate and FSQ configuration for a single property stream."""

    downsample_stride: int  # relative to 50 Hz backbone; 0 means global pooling
    num_global_tokens: int = 0
    fsq_levels: Tuple[int, ...] = (8, 8, 5, 5)
    include_global_token: bool = False  # e.g., global BPM summary token for rhythm


DEFAULT_HEAD_SPECS: Dict[str, PropertyHeadSpec] = {
    # 50 Hz / 4 = 12.5 Hz (1 token / 80 ms) -> 16,000 discrete FSQ codes
    "speech": PropertyHeadSpec(downsample_stride=4, fsq_levels=(8, 8, 5, 5, 5)),
    # 50 Hz / 8 = 6.25 Hz (1 token / 160 ms) -> 1,000 codes
    "prosody": PropertyHeadSpec(downsample_stride=8, fsq_levels=(8, 5, 5, 5)),
    # 50 Hz / 12 = ~4.17 Hz + 1 global BPM token -> 1,000 codes
    "rhythm": PropertyHeadSpec(downsample_stride=12, fsq_levels=(8, 5, 5, 5), include_global_token=True),
    # 50 Hz / 8 = 6.25 Hz -> 1,600 codes
    "harmony": PropertyHeadSpec(downsample_stride=8, fsq_levels=(8, 8, 5, 5)),
    # Static clip-level representation: 4 global tokens via Attentive Statistics Pooling
    "timbre": PropertyHeadSpec(downsample_stride=0, num_global_tokens=4, fsq_levels=(8, 8, 5, 5)),
    # 50 Hz / 16 = 3.125 Hz -> 1,600 codes
    "scene": PropertyHeadSpec(downsample_stride=16, fsq_levels=(8, 8, 5, 5)),
}


@dataclass
class TokenizerConfig:
    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 480  # 50 Hz base frame rate at 24 kHz
    n_mels: int = 128
    backbone_dim: int = 768
    backbone_layers: int = 8
    backbone_heads: int = 12
    backbone_conv_kernel: int = 15
    token_dim: int = 256
    dropout: float = 0.1
    use_fsq: bool = True
    use_grl: bool = True
    use_recon_decoder: bool = True
    num_speech_classes: int = 1024
    num_prosody_dims: int = 4
    num_harmony_classes: int = 25
    num_timbre_classes: int = 512
    num_scene_classes: int = 527
    head_specs: Dict[str, PropertyHeadSpec] = field(default_factory=lambda: dict(DEFAULT_HEAD_SPECS))

    @property
    def base_frame_rate(self) -> float:
        return self.sample_rate / float(self.hop_length)

    @classmethod
    def from_yaml(cls, path: str) -> "TokenizerConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        model_cfg = raw.get("model", raw)
        return cls(**{k: v for k, v in model_cfg.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class AdapterConfig:
    token_dim: int = 256
    llm_hidden_size: int = 3584
    projector_hidden_dim: int = 2048
    use_switch_film: bool = True
    dropout: float = 0.05


@dataclass
class LossWeights:
    speech: float = 1.0
    prosody: float = 0.5
    rhythm_beat: float = 1.0
    rhythm_bpm: float = 0.5
    harmony: float = 1.0
    timbre: float = 0.8
    scene: float = 0.8
    orthogonality: float = 0.15
    grl_leakage: float = 0.1
    reconstruction: float = 0.5
