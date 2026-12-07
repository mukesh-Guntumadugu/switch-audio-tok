#!/usr/bin/env python3
"""Stage 1 Trainer: Train SwitchAudioTokenizer (single-GPU/MPS/CPU or 2x8 A6000 DDP).

Examples:
  # Fast local smoke test on synthetic multi-property audio
  python scripts/train_tokenizer.py --config configs/tokenizer_tiny.yaml --synthetic

  # Real 16-GPU 2-node A6000 run with a JSONL manifest
  torchrun --nnodes=2 --nproc_per_node=8 ... scripts/train_tokenizer.py \
      --config configs/tokenizer_base.yaml --manifest /data/audio_manifest.jsonl
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import random
import sys
import time
import yaml

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switch_audio_tok import (
    LossWeights,
    SwitchAudioLoss,
    SwitchAudioTokenizer,
    SwitchConfig,
    TokenizerConfig,
)
from switch_audio_tok.data import AudioManifestDataset, SyntheticMultiPropertyAudioDataset


def setup_distributed() -> tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return True, rank, world_size, local_rank, device

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return False, 0, 1, 0, device


def cosine_lr(step: int, warmup: int, max_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    progress = min(1.0, (step - warmup) / float(max(1, max_steps - warmup)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--manifest", type=str, default=None, help="JSONL audio manifest path")
    parser.add_argument("--synthetic", action="store_true", help="Use built-in synthetic multi-property dataset")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps from YAML")
    parser.add_argument("--device", type=str, default=None, help="Force device (cpu/mps/cuda)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    tok_cfg = TokenizerConfig.from_yaml(args.config)
    train_cfg = raw_cfg["training"]
    loss_w = LossWeights(**raw_cfg.get("loss_weights", {}))
    max_steps = args.max_steps or int(train_cfg["max_steps"])

    is_dist, rank, world_size, local_rank, device = setup_distributed()
    if args.device and not is_dist:
        device = torch.device(args.device)
    is_main = rank == 0

    seed = int(train_cfg.get("seed", 42)) + rank
    random.seed(seed)
    torch.manual_seed(seed)

    # Dataset
    if args.synthetic or not args.manifest:
        dataset = SyntheticMultiPropertyAudioDataset(
            num_samples=max(256, max_steps * int(train_cfg["batch_size_per_gpu"]) * 2),
            sample_rate=tok_cfg.sample_rate,
            clip_seconds=float(train_cfg.get("clip_seconds", 4.0)),
            num_speech_classes=tok_cfg.num_speech_classes,
            num_harmony_classes=tok_cfg.num_harmony_classes,
            num_timbre_classes=tok_cfg.num_timbre_classes,
            num_scene_classes=tok_cfg.num_scene_classes,
            seed=seed,
        )
    else:
        dataset = AudioManifestDataset(
            manifest_path=args.manifest,
            sample_rate=tok_cfg.sample_rate,
            clip_seconds=float(train_cfg.get("clip_seconds", 10.0)),
            num_scene_classes=tok_cfg.num_scene_classes,
        )

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if is_dist else None
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size_per_gpu"]),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0 if args.synthetic else 4,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = SwitchAudioTokenizer(tok_cfg).to(device)
    criterion = SwitchAudioLoss(tok_cfg, weights=loss_w).to(device)

    if is_main:
        p_counts = model.count_parameters()
        print(f"[SwitchAudioTok Stage 1] device={device} world_size={world_size}")
        print(f"  Total params: {p_counts['total'] / 1e6:.2f}M (backbone={p_counts['backbone'] / 1e6:.2f}M, heads={p_counts['heads_total'] / 1e6:.2f}M)")

    if is_dist:
        # find_unused_parameters=True enables sparse switch-dropout during DDP training
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )

    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        betas=(0.9, 0.95),
    )

    use_bf16 = bool(train_cfg.get("bf16", False)) and device.type == "cuda"
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    switch_drop_prob = float(train_cfg.get("switch_dropout_prob", 0.25))
    log_every = int(train_cfg.get("log_every", 10))
    save_every = int(train_cfg.get("save_every", 1000))
    out_dir = Path(train_cfg.get("output_dir", "checkpoints/tokenizer"))
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    data_iter = iter(loader)
    epoch = 0
    t0 = time.perf_counter()

    model.train()
    criterion.train()

    for step in range(1, max_steps + 1):
        lr = cosine_lr(
            step - 1,
            warmup=int(train_cfg.get("warmup_steps", 100)),
            max_steps=max_steps,
            base_lr=float(train_cfg["learning_rate"]),
            min_lr=float(train_cfg.get("min_lr", 1e-5)),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_metrics = {}

        for micro in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                data_iter = iter(loader)
                batch = next(data_iter)

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            waveform = batch.pop("waveform")

            # Use ALL switches most of the time (for reconstruction + full supervision),
            # and randomly flip subsets OFF on `switch_drop_prob` steps for switch robustness.
            if rng.random() < switch_drop_prob:
                switches = SwitchConfig.sample_random(keep_prob=0.65, rng=rng)
                do_recon = False
            else:
                switches = SwitchConfig.all_on()
                do_recon = tok_cfg.use_recon_decoder

            # Keep switch choice synchronized across DDP ranks
            if is_dist:
                flags_t = torch.tensor(switches.as_mask_list() + [float(do_recon)], device=device)
                dist.broadcast(flags_t, src=0)
                flags_list = [bool(v > 0.5) for v in flags_t.tolist()]
                switches = SwitchConfig(*flags_list[:6])
                do_recon = flags_list[6]

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(waveform, switches=switches, return_aux=True, reconstruct=do_recon)
                grl_lambda = min(1.0, step / max(1.0, max_steps * 0.3))
                loss, metrics = criterion(out, batch, grl_lambda=grl_lambda)
                scaled_loss = loss / grad_accum

            scaled_loss.backward()
            step_metrics = metrics

        torch.nn.utils.clip_grad_norm_(params, float(train_cfg.get("clip_grad_norm", 1.0)))
        optimizer.step()

        if is_main and (step % log_every == 0 or step == 1 or step == max_steps):
            elapsed = time.perf_counter() - t0
            parts = [f"step={step}/{max_steps}", f"lr={lr:.2e}", f"loss={step_metrics.get('loss_total', 0):.4f}"]
            if "bpm_mae" in step_metrics:
                parts.append(f"bpm_mae={step_metrics['bpm_mae']:.1f}")
            if "loss_ortho" in step_metrics:
                parts.append(f"ortho={step_metrics['loss_ortho']:.4f}")
            if "loss_recon" in step_metrics:
                parts.append(f"recon={step_metrics['loss_recon']:.4f}")
            parts.append(f"active={len(switches.active_properties())}/6")
            parts.append(f"{elapsed:.1f}s")
            print(" | ".join(parts), flush=True)

        if is_main and (step % save_every == 0 or step == max_steps):
            raw_model = model.module if isinstance(model, DDP) else model
            ckpt_path = out_dir / f"tokenizer_step_{step}.pt"
            torch.save(
                {
                    "step": step,
                    "tokenizer_config": tok_cfg.to_dict(),
                    "model_state_dict": raw_model.state_dict(),
                    "criterion_state_dict": criterion.state_dict(),
                },
                ckpt_path,
            )
            print(f"  Saved checkpoint -> {ckpt_path}", flush=True)

    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
