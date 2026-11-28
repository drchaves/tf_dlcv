"""Training, fine-tuning, quantitative evaluation, and qualitative visualization for MSLKAD.

Integrates:
- `src/mslkad_adapter.py` (official MSLKAD model, optimizer, scheduler, dataloaders, checkpoints)
- `src/losses.py` (`baseline`, `loss_edge`, `loss_ssim`, `loss_lpips`, `loss_hybrid`)
- `src/metrics.py` (BT.601 Y-channel PSNR/SSIM, LPIPS, CUDA Event latency, Peak VRAM)
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.losses import build_loss
from src.metrics import (
    MetricsEvaluator,
    benchmark_inference_latency,
    compute_psnr_ssim,
    get_peak_vram_mb,
    reset_vram_stats,
)
from src.mslkad_adapter import (
    build_dataloaders,
    build_mslkad_model,
    build_optimizer_and_scheduler,
    load_mslkad_checkpoint,
    load_mslkad_config,
    mslkad_forward_image,
    mslkad_save_tensor,
    save_mslkad_checkpoint,
    set_global_seed,
)

logger = logging.getLogger(__name__)


@dataclass
class ExperimentRunConfig:
    """Complete configuration for a single deraining training + evaluation run."""

    exp_id: str
    variant_name: str
    loss_type: str
    lambda_weight: float
    data_root: Union[str, Path]
    dataset_name: str
    epochs: int = 30
    batch_size: int = 2
    grad_accum_steps: int = 4
    patch_size: int = 128
    lr: float = 1e-4
    num_workers: int = 4
    train_subset_size: Optional[int] = None
    eval_subset_size: Optional[int] = None
    pretrained_weights: Optional[Union[str, Path]] = None
    vgg_model_path: Optional[Union[str, Path]] = None
    use_vgg_loss: bool = True
    include_lpips_in_hybrid: bool = True
    lpips_net: str = "alex"
    eval_tile_size: int = 0
    eval_tile_overlap: int = 32
    latency_input_size: int = 256
    latency_warmup: int = 10
    latency_iters: int = 30
    max_qualitative_panels: int = 4
    save_all_restored: bool = False
    tiny_debug_arch: bool = False
    use_amp: bool = False
    grad_clip_norm: float = 0.0
    seed: int = 42
    checkpoints_dir: Union[str, Path] = "checkpoints"
    outputs_dir: Union[str, Path] = "outputs"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _select_high_detail_crop_box(
    rainy_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    crop_size: int = 80,
) -> Tuple[int, int, int, int]:
    """Choose a `(y0, x0, h, w)` region with strong rain+edge activity for zoom panels."""
    h, w, _ = clean_rgb.shape
    ch = min(crop_size, max(16, h // 3))
    cw = min(crop_size, max(16, w // 3))
    if h <= ch or w <= cw:
        return 0, 0, h, w

    diff_map = np.mean(np.abs(rainy_rgb.astype(np.float32) - clean_rgb.astype(np.float32)), axis=-1)
    gy, gx = np.gradient(np.mean(clean_rgb.astype(np.float32), axis=-1))
    salience = 0.6 * diff_map + 0.4 * np.hypot(gx, gy)

    best_score = -1.0
    best_yx = (h // 4, w // 4)
    stride_y = max(4, (h - ch) // 8)
    stride_x = max(4, (w - cw) // 8)
    for y0 in range(0, h - ch + 1, stride_y):
        for x0 in range(0, w - cw + 1, stride_x):
            score = float(salience[y0 : y0 + ch, x0 : x0 + cw].mean())
            if score > best_score:
                best_score = score
                best_yx = (y0, x0)
    return best_yx[0], best_yx[1], ch, cw


def save_qualitative_panel(
    rainy_t: torch.Tensor,
    restored_t: torch.Tensor,
    clean_t: torch.Tensor,
    save_path: Union[str, Path],
    *,
    title: str,
    psnr_db: float,
    ssim_val: float,
    lpips_val: float,
) -> None:
    """Save a 2-row qualitative comparison figure (full image + zoomed ROI + residual map)."""
    rainy = rainy_t.detach().cpu()[0].clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    restored = restored_t.detach().cpu()[0].clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    clean = clean_t.detach().cpu()[0].clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    err_map = np.clip(np.mean(np.abs(restored - clean), axis=-1) * 4.0, 0.0, 1.0)

    y0, x0, ch, cw = _select_high_detail_crop_box(rainy, clean)

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4), dpi=180)
    fig.suptitle(
        f"{title}  |  PSNR(Y): {psnr_db:.2f} dB   SSIM(Y): {ssim_val:.4f}   LPIPS: {lpips_val:.4f}",
        fontsize=11,
        fontweight="bold",
    )

    top_Specs = [
        (rainy, "Rainy Input", None),
        (restored, "Restored (MSLKAD)", None),
        (clean, "Ground Truth", None),
        (err_map, "Error |Ŷ - Y| ×4", "inferno"),
    ]
    for col, (img, col_title, cmap) in enumerate(top_Specs):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        if cmap is None:
            ax_top.imshow(img)
            ax_bot.imshow(img[y0 : y0 + ch, x0 : x0 + cw])
        else:
            ax_top.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
            ax_bot.imshow(img[y0 : y0 + ch, x0 : x0 + cw], cmap=cmap, vmin=0.0, vmax=1.0)

        rect = patches.Rectangle(
            (x0, y0), cw, ch, linewidth=1.5, edgecolor="#00e5ff", facecolor="none"
        )
        ax_top.add_patch(rect)
        ax_top.set_title(col_title, fontsize=10)
        ax_bot.set_title(f"Zoom [{x0}:{x0+cw}, {y0}:{y0+ch}]", fontsize=8.5)
        ax_top.axis("off")
        ax_bot.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    eval_loader: DataLoader,
    *,
    device: torch.device,
    lpips_net: str = "alex",
    tile_size: int = 0,
    tile_overlap: int = 32,
    qualitative_dir: Optional[Path] = None,
    restored_dir: Optional[Path] = None,
    variant_label: str = "",
    max_qualitative_panels: int = 4,
    evaluator: Optional[MetricsEvaluator] = None,
) -> Dict[str, Any]:
    """Run paired evaluation on `eval_loader` and optionally save qualitative crops."""
    was_training = model.training
    model.eval()

    metric_eval = evaluator or MetricsEvaluator(
        device=device, lpips_net=lpips_net, test_y_channel=True, crop_border=0
    )
    metric_eval.reset()

    if qualitative_dir is not None:
        qualitative_dir.mkdir(parents=True, exist_ok=True)
    if restored_dir is not None:
        restored_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    saved_panels = 0
    try:
        for idx, (rainy, clean, filenames) in enumerate(eval_loader):
            rainy_dev = rainy.to(device, dtype=torch.float32, non_blocking=True)
            clean_dev = clean.to(device, dtype=torch.float32, non_blocking=True)

            restored = mslkad_forward_image(
                model, rainy_dev, tile_size=tile_size, tile_overlap=tile_overlap
            )
            sample_scores = metric_eval.update(restored, clean_dev)

            fname = filenames[0] if isinstance(filenames, (list, tuple)) else str(filenames)
            stem = Path(fname).stem

            if restored_dir is not None:
                mslkad_save_tensor(restored, restored_dir / f"{stem}.png")

            if qualitative_dir is not None and saved_panels < max_qualitative_panels:
                save_qualitative_panel(
                    rainy_dev,
                    restored,
                    clean_dev,
                    qualitative_dir / f"{stem}_panel.png",
                    title=f"{variant_label} — {fname}",
                    psnr_db=sample_scores["psnr_db"],
                    ssim_val=sample_scores["ssim"],
                    lpips_val=sample_scores["lpips"],
                )
                saved_panels += 1
    finally:
        model.train(was_training)

    eval_time_sec = time.perf_counter() - t0
    agg = metric_eval.compute()
    agg["eval_time_sec"] = float(eval_time_sec)
    return agg


def run_single_experiment(cfg: ExperimentRunConfig) -> Dict[str, Any]:
    """Execute training/fine-tuning + evaluation + latency/VRAM profiling for one variant."""
    set_global_seed(cfg.seed, deterministic=True)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        reset_vram_stats(device)

    train_loader, eval_loader = build_dataloaders(
        cfg.data_root,
        patch_size=cfg.patch_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        train_subset_size=cfg.train_subset_size,
        eval_subset_size=cfg.eval_subset_size,
        seed=cfg.seed,
    )

    mslkad_cfg = load_mslkad_config()
    model, mslkad_cfg = build_mslkad_model(
        mslkad_cfg,
        pretrained_weights=cfg.pretrained_weights,
        device=device,
        tiny_debug_arch=cfg.tiny_debug_arch,
    )

    accum_steps = max(1, int(cfg.grad_accum_steps))
    steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
    total_iters = max(1, cfg.epochs * steps_per_epoch)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, mslkad_cfg, total_iterations=total_iters, lr_override=cfg.lr
    )

    criterion = build_loss(
        loss_type=cfg.loss_type,
        lambda_weight=cfg.lambda_weight,
        include_lpips_in_hybrid=cfg.include_lpips_in_hybrid,
        lpips_net=cfg.lpips_net,
        vgg_model_path=cfg.vgg_model_path,
        use_vgg=cfg.use_vgg_loss,
        device=device,
    )

    evaluator = MetricsEvaluator(device=device, lpips_net=cfg.lpips_net, test_y_channel=True)

    ckp_dir = Path(cfg.checkpoints_dir).expanduser()
    ckp_dir.mkdir(parents=True, exist_ok=True)
    best_ckp_path = ckp_dir / f"{cfg.exp_id}_best.pt"
    last_ckp_path = ckp_dir / f"{cfg.exp_id}_last.pt"

    exp_out_dir = Path(cfg.outputs_dir).expanduser() / cfg.exp_id
    qual_dir = exp_out_dir / "qualitative"
    rest_dir = (exp_out_dir / "restored") if cfg.save_all_restored else None

    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))

    best_psnr = float("-inf")
    global_step = 0
    last_loss_val = 0.0

    logger.info(
        "[%s] Starting training: variant=%s loss=%s lambda=%.4f epochs=%d micro_bs=%d accum=%d (eff_bs=%d) opt_steps/epoch=%d device=%s",
        cfg.exp_id,
        cfg.variant_name,
        cfg.loss_type,
        cfg.lambda_weight,
        cfg.epochs,
        cfg.batch_size,
        accum_steps,
        cfg.batch_size * accum_steps,
        steps_per_epoch,
        device,
    )

    train_t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_losses: List[float] = []
        optimizer.zero_grad(set_to_none=True)
        num_batches = len(train_loader)

        for batch_idx, (rainy_batch, clean_batch) in enumerate(train_loader, start=1):
            rainy_batch = rainy_batch.to(device, dtype=torch.float32, non_blocking=True)
            clean_batch = clean_batch.to(device, dtype=torch.float32, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(cfg.use_amp and device.type == "cuda")):
                pred_batch = model(rainy_batch)
            # Compute composite perceptual/structural losses in FP32 to prevent FP16 underflow
            raw_loss = criterion(pred_batch.float(), clean_batch.float())

            if not torch.isfinite(raw_loss):
                raise RuntimeError(
                    f"[{cfg.exp_id}] Non-finite training loss ({raw_loss.item()}) at epoch {epoch}, batch {batch_idx}."
                )

            # Normalize by actual window size (handles partial trailing accumulation window)
            is_last_batch = batch_idx == num_batches
            window_denom = (
                accum_steps
                if (not is_last_batch or num_batches % accum_steps == 0)
                else (num_batches % accum_steps)
            )
            scaled_loss = raw_loss / float(window_denom)
            scaler.scale(scaled_loss).backward()

            last_loss_val = float(raw_loss.detach().item())
            epoch_losses.append(last_loss_val)

            if (batch_idx % accum_steps == 0) or is_last_batch:
                if cfg.grad_clip_norm > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if (not cfg.tiny_debug_arch) and (batch_idx % 80 == 0):
                logger.info(
                    "[%s] Epoch [%d/%d] Batch [%d/%d] step=%d loss=%.5f lr=%.2e",
                    cfg.exp_id,
                    epoch,
                    cfg.epochs,
                    batch_idx,
                    num_batches,
                    global_step,
                    last_loss_val,
                    optimizer.param_groups[0]["lr"],
                )

        # Lightweight validation PSNR check at epoch end (or final epoch) to track best model
        should_validate = (epoch == cfg.epochs) or (cfg.epochs <= 10) or (epoch % max(1, cfg.epochs // 5) == 0)
        if should_validate:
            model.eval()
            val_psnrs: List[float] = []
            with torch.inference_mode():
                for v_rainy, v_clean, _ in eval_loader:
                    v_rainy = v_rainy.to(device, dtype=torch.float32)
                    v_pred = mslkad_forward_image(
                        model, v_rainy, tile_size=cfg.eval_tile_size, tile_overlap=cfg.eval_tile_overlap
                    )
                    p_val, _ = compute_psnr_ssim(v_pred, v_clean, test_y_channel=True)
                    val_psnrs.append(p_val)
            mean_val_psnr = float(np.mean(val_psnrs))
            logger.info(
                "[%s] Epoch [%d/%d] mean_loss=%.5f val_PSNR(Y)=%.4f dB lr=%.2e",
                cfg.exp_id,
                epoch,
                cfg.epochs,
                float(np.mean(epoch_losses)),
                mean_val_psnr,
                optimizer.param_groups[0]["lr"],
            )
            if mean_val_psnr >= best_psnr:
                best_psnr = mean_val_psnr
                save_mslkad_checkpoint(
                    best_ckp_path,
                    model,
                    step=global_step,
                    epoch=epoch,
                    loss_value=last_loss_val,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    best_psnr=best_psnr,
                    extra_metadata={"exp_id": cfg.exp_id, "variant_name": cfg.variant_name},
                )

    train_time_sec = time.perf_counter() - train_t0
    train_peak_vram_mb = get_peak_vram_mb(device)

    save_mslkad_checkpoint(
        last_ckp_path,
        model,
        step=global_step,
        epoch=cfg.epochs,
        loss_value=last_loss_val,
        optimizer=optimizer,
        scheduler=scheduler,
        best_psnr=best_psnr,
        extra_metadata={"exp_id": cfg.exp_id, "variant_name": cfg.variant_name},
    )

    # Restore best checkpoint for final benchmark evaluation and qualitative visuals
    if best_ckp_path.is_file():
        load_mslkad_checkpoint(model, best_ckp_path)

    eval_metrics = evaluate_model(
        model,
        eval_loader,
        device=device,
        lpips_net=cfg.lpips_net,
        tile_size=cfg.eval_tile_size,
        tile_overlap=cfg.eval_tile_overlap,
        qualitative_dir=qual_dir,
        restored_dir=rest_dir,
        variant_label=f"{cfg.variant_name} (λ={cfg.lambda_weight:g})",
        max_qualitative_panels=cfg.max_qualitative_panels,
        evaluator=evaluator,
    )

    latency_stats = benchmark_inference_latency(
        model,
        input_shape=(1, 3, cfg.latency_input_size, cfg.latency_input_size),
        device=device,
        num_warmup=cfg.latency_warmup,
        num_iters=cfg.latency_iters,
    )

    peak_vram_mb = max(train_peak_vram_mb, latency_stats["peak_vram_mb"], get_peak_vram_mb(device))

    result = {
        "num_eval_images": int(eval_metrics["num_eval_images"]),
        "psnr_db": float(eval_metrics["psnr_db"]),
        "ssim": float(eval_metrics["ssim"]),
        "lpips": float(eval_metrics["lpips"]),
        "latency_ms_mean": float(latency_stats["latency_ms_mean"]),
        "latency_ms_p95": float(latency_stats["latency_ms_p95"]),
        "fps": float(latency_stats["fps"]),
        "peak_vram_mb": float(peak_vram_mb),
        "train_time_sec": float(train_time_sec),
        "eval_time_sec": float(eval_metrics["eval_time_sec"]),
        "best_checkpoint": str(best_ckp_path),
    }

    del model, criterion, evaluator, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result
