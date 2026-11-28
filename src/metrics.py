"""Quantitative quality and efficiency metrics for Single-Image Deraining (ICIP 2026).

Provides:
- PSNR (dB) and SSIM following MSLKAD's official evaluation protocol:
  unclamped float RGB -> ITU-R BT.601 luminance (Y channel in [0, 255]),
  zero border cropping, and replicated-border Gaussian SSIM, with optional RGB mode.
- Perceptual distance LPIPS (Zhang et al., CVPR 2018) on RGB tensors in [-1, 1].
- CUDA-synchronized inference latency (`latency_ms_mean`, `latency_ms_p95`, `fps`)
  using `torch.cuda.Event(enable_timing=True)` and `torch.cuda.synchronize()` after warm-up.
- Peak GPU memory tracking (`peak_vram_mb`) via `torch.cuda.max_memory_allocated()`.
- Optional parameter count & MACs/FLOPs profiling (`thop` / `fvcore`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

try:
    import lpips as _lpips_pkg

    _HAS_LPIPS = True
except ImportError:
    _lpips_pkg = None
    _HAS_LPIPS = False


# Cache the 3D Gaussian Conv3d kernel used by MSLKAD's official SSIM so we do not
# re-allocate it on every evaluated image.
_CACHED_3D_SSIM_CONV: Optional[nn.Conv3d] = None


def _gaussian_kernel_1d(ksize: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Analytical 1D Gaussian column vector matching `cv2.getGaussianKernel(ksize, sigma)`."""
    coords = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    g = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g /= g.sum()
    return g.reshape(ksize, 1)


def _get_mslkad_3d_gaussian_conv() -> nn.Conv3d:
    """Build (once) the exact 11x11x11 Gaussian Conv3d used in `MSLKAD/util/metric_util.py`."""
    global _CACHED_3D_SSIM_CONV
    if _CACHED_3D_SSIM_CONV is None:
        kernel_1d = _gaussian_kernel_1d(11, 1.5)
        window_2d = np.outer(kernel_1d, kernel_1d.transpose())
        kernel_3d = torch.tensor(
            np.stack([window_2d * k for k in kernel_1d], axis=0),
            dtype=torch.float32,
        )
        conv3d = nn.Conv3d(
            1,
            1,
            kernel_size=(11, 11, 11),
            stride=1,
            padding=(5, 5, 5),
            bias=False,
            padding_mode="replicate",
        )
        conv3d.weight.requires_grad_(False)
        with torch.no_grad():
            conv3d.weight[0, 0].copy_(kernel_3d)
        conv3d.eval()
        _CACHED_3D_SSIM_CONV = conv3d
    return _CACHED_3D_SSIM_CONV


def rgb_tensor_to_bt601_y255(tensor_chw: torch.Tensor) -> np.ndarray:
    """Convert a `[3, H, W]` float RGB tensor in `[0, 1]` to BT.601 Y in `[0, 255]`.

    Matches `MSLKAD/util/metric_util.py:tensor2img` + `rgb2ycbcr(..., y_only=True)`
    and `MSLKAD/util/inference.py:y_metrics` (no clamping or uint8 quantization).
    """
    if tensor_chw.ndim != 3 or tensor_chw.shape[0] != 3:
        raise ValueError(f"Expected [3, H, W] RGB tensor, got shape {tuple(tensor_chw.shape)}")
    arr = tensor_chw.detach().cpu().float().permute(1, 2, 0).numpy()  # [H, W, 3] float32
    y_255 = np.dot(arr, np.array([65.481, 128.553, 24.966], dtype=np.float32)) + np.float32(16.0)
    # In MSLKAD: _convert_output_type_range divides float32 by 255., then tensor2img multiplies by 255
    y_norm = (y_255 / np.float32(255.0)).astype(np.float32)
    return (y_norm * 255.0).astype(np.float64)[..., None]  # [H, W, 1] float64


def _prepare_eval_pair_hwc255(
    pred: torch.Tensor,
    target: torch.Tensor,
    crop_border: int = 0,
    test_y_channel: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare `[H, W, C]` float64 arrays in `[0, 255]` scale for a single image pair."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch between pred {tuple(pred.shape)} and target {tuple(target.shape)}")
    if pred.ndim != 3 or pred.shape[0] != 3:
        raise ValueError(f"Expected single image [3, H, W], got {tuple(pred.shape)}")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("Metrics require finite prediction and target tensors.")

    if test_y_channel:
        img1 = rgb_tensor_to_bt601_y255(pred)
        img2 = rgb_tensor_to_bt601_y255(target)
    else:
        img1 = pred.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy().astype(np.float64) * 255.0
        img2 = target.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy().astype(np.float64) * 255.0

    if crop_border > 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, :]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, :]
    return img1, img2


def _psnr_from_hwc255(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = float(np.mean((img1 - img2) ** 2))
    if mse == 0.0:
        return float("inf")
    max_value = 1.0 if img1.max() <= 1.0 else 255.0
    return float(20.0 * np.log10(max_value / np.sqrt(mse)))


def _ssim_3d_from_hwc255(img1: np.ndarray, img2: np.ndarray) -> float:
    """Exact replica of `MSLKAD/util/metric_util.py:_ssim_3d` using cached Conv3d."""
    max_value = 1.0 if img1.max() <= 1.0 else 255.0
    c1 = (0.01 * max_value) ** 2
    c2 = (0.03 * max_value) ** 2

    conv3d = _get_mslkad_3d_gaussian_conv()
    t1 = torch.from_numpy(img1.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, C]
    t2 = torch.from_numpy(img2.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        mu1 = conv3d(t1).squeeze(0).squeeze(0)
        mu2 = conv3d(t2).squeeze(0).squeeze(0)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = conv3d(t1 * t1).squeeze(0).squeeze(0) - mu1_sq
        sigma2_sq = conv3d(t2 * t2).squeeze(0).squeeze(0) - mu2_sq
        sigma12 = conv3d(t1 * t2).squeeze(0).squeeze(0) - mu1_mu2

        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        )
        return float(ssim_map.mean().item())


def compute_psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    crop_border: int = 0,
    test_y_channel: bool = True,
) -> float:
    """Compute mean PSNR (dB) over a `[B, 3, H, W]` or `[3, H, W]` tensor pair."""
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    if pred.ndim != 4:
        raise ValueError(f"Expected 3D or 4D tensor, got {tuple(pred.shape)}")

    scores: List[float] = []
    for i in range(pred.shape[0]):
        img1, img2 = _prepare_eval_pair_hwc255(
            pred[i], target[i], crop_border=crop_border, test_y_channel=test_y_channel
        )
        scores.append(_psnr_from_hwc255(img1, img2))
    return float(np.mean(scores))


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    crop_border: int = 0,
    test_y_channel: bool = True,
) -> float:
    """Compute mean SSIM over a `[B, 3, H, W]` or `[3, H, W]` tensor pair."""
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    if pred.ndim != 4:
        raise ValueError(f"Expected 3D or 4D tensor, got {tuple(pred.shape)}")

    scores: List[float] = []
    for i in range(pred.shape[0]):
        img1, img2 = _prepare_eval_pair_hwc255(
            pred[i], target[i], crop_border=crop_border, test_y_channel=test_y_channel
        )
        scores.append(_ssim_3d_from_hwc255(img1, img2))
    return float(np.mean(scores))


def compute_psnr_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    crop_border: int = 0,
    test_y_channel: bool = True,
) -> Tuple[float, float]:
    """Jointly compute `(psnr_db, ssim)` avoiding duplicate Y-channel conversion."""
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    if pred.ndim != 4:
        raise ValueError(f"Expected 3D or 4D tensor, got {tuple(pred.shape)}")

    psnr_list: List[float] = []
    ssim_list: List[float] = []
    for i in range(pred.shape[0]):
        img1, img2 = _prepare_eval_pair_hwc255(
            pred[i], target[i], crop_border=crop_border, test_y_channel=test_y_channel
        )
        psnr_list.append(_psnr_from_hwc255(img1, img2))
        ssim_list.append(_ssim_3d_from_hwc255(img1, img2))
    return float(np.mean(psnr_list)), float(np.mean(ssim_list))


class LPIPSMetric(nn.Module):
    """Learned Perceptual Image Patch Similarity (LPIPS) wrapper for `[0, 1]` RGB tensors."""

    def __init__(
        self,
        net: str = "alex",
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        if not _HAS_LPIPS:
            raise ImportError(
                "Package 'lpips' is required for perceptual LPIPS evaluation. "
                "Install it with: pip install lpips>=0.1.4"
            )
        self.target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.loss_fn = _lpips_pkg.LPIPS(net=net, verbose=False).to(self.target_device).eval()
        for param in self.loss_fn.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True) -> "LPIPSMetric":
        super().train(False)
        self.loss_fn.eval()
        return self

    @torch.inference_mode()
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        if pred.ndim == 3:
            pred = pred.unsqueeze(0)
            target = target.unsqueeze(0)
        if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
            raise ValueError(f"LPIPS expects matching [B, 3, H, W] RGB tensors, got {tuple(pred.shape)}")

        # Rescale [0, 1] -> [-1, 1] as expected by LPIPS backbones
        pred_norm = 2.0 * torch.clamp(pred.to(self.target_device, dtype=torch.float32), 0.0, 1.0) - 1.0
        tgt_norm = 2.0 * torch.clamp(target.to(self.target_device, dtype=torch.float32), 0.0, 1.0) - 1.0
        dist = self.loss_fn(pred_norm, tgt_norm)
        return float(dist.mean().item())


def reset_vram_stats(device: Optional[Union[str, torch.device]] = None) -> None:
    """Reset PyTorch CUDA peak memory statistics on `device` (no-op on CPU)."""
    if not torch.cuda.is_available():
        return
    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)


def get_peak_vram_mb(device: Optional[Union[str, torch.device]] = None) -> float:
    """Return peak allocated CUDA VRAM in MiB (`torch.cuda.max_memory_allocated()`)."""
    if not torch.cuda.is_available():
        return 0.0
    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return 0.0
    torch.cuda.synchronize(dev)
    return float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))


@torch.inference_mode()
def benchmark_inference_latency(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    *,
    device: Optional[Union[str, torch.device]] = None,
    num_warmup: int = 10,
    num_iters: int = 50,
    forward_fn: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, float]:
    """Measure synchronized inference latency (mean, p95, FPS) and peak VRAM.

    Uses `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()` on CUDA
    devices after `num_warmup` warm-up passes, and falls back to `time.perf_counter()`
    on CPU for smoke testing.
    """
    if num_warmup < 0 or num_iters < 1:
        raise ValueError("Require num_warmup >= 0 and num_iters >= 1.")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)

    was_training = model.training
    model = model.to(dev).eval()
    dummy_input = torch.rand(input_shape, dtype=torch.float32, device=dev)
    runner = forward_fn if forward_fn is not None else (lambda m, x: m(x))

    latencies_ms: List[float] = []
    try:
        # Warm-up passes (excluded from timing)
        for _ in range(num_warmup):
            _ = runner(model, dummy_input)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        # Timed passes
        if dev.type == "cuda":
            for _ in range(num_iters):
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = runner(model, dummy_input)
                end_event.record()
                torch.cuda.synchronize(dev)
                latencies_ms.append(float(start_event.elapsed_time(end_event)))
            peak_vram_mb = get_peak_vram_mb(dev)
        else:
            for _ in range(num_iters):
                t0 = time.perf_counter()
                _ = runner(model, dummy_input)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_vram_mb = 0.0
    finally:
        model.train(was_training)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    batch_size = int(input_shape[0])
    fps = float((1000.0 * batch_size) / mean_ms) if mean_ms > 0.0 else 0.0

    return {
        "latency_ms_mean": mean_ms,
        "latency_ms_p95": p95_ms,
        "fps": fps,
        "peak_vram_mb": peak_vram_mb,
    }


def profile_model_complexity(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Optional[float]]:
    """Compute parameter count (M) and MACs (G) when `thop` or `fvcore` is installed."""
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    macs_g: Optional[float] = None

    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    was_training = model.training
    model.eval()
    dummy = torch.zeros(input_shape, dtype=torch.float32, device=dev)
    try:
        try:
            from fvcore.nn import FlopCountAnalysis

            with torch.no_grad():
                macs_g = float(FlopCountAnalysis(model, dummy).total() / 1e9)
        except Exception:
            try:
                import copy
                from thop import profile as thop_profile

                model_copy = copy.deepcopy(model).to(dev).eval()
                with torch.no_grad():
                    macs, _ = thop_profile(model_copy, inputs=(dummy,), verbose=False)
                macs_g = float(macs / 1e9)
            except Exception:
                macs_g = None
    finally:
        model.train(was_training)

    return {
        "params_m": float(params_m),
        "macs_g": macs_g,
    }


@dataclass
class MetricsEvaluator:
    """Stateful accumulator for dataset-level PSNR, SSIM, and LPIPS evaluation."""

    device: Union[str, torch.device] = field(
        default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    lpips_net: str = "alex"
    test_y_channel: bool = True
    crop_border: int = 0

    _lpips_metric: Optional[LPIPSMetric] = field(default=None, init=False, repr=False)
    _psnr_values: List[float] = field(default_factory=list, init=False, repr=False)
    _ssim_values: List[float] = field(default_factory=list, init=False, repr=False)
    _lpips_values: List[float] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self._lpips_metric = LPIPSMetric(net=self.lpips_net, device=self.device)

    def reset(self) -> None:
        """Clear accumulated per-image scores."""
        self._psnr_values.clear()
        self._ssim_values.clear()
        self._lpips_values.clear()

    @torch.inference_mode()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
        """Evaluate a `[B, 3, H, W]` or `[3, H, W]` batch and append per-image scores."""
        if pred.ndim == 3:
            pred = pred.unsqueeze(0)
            target = target.unsqueeze(0)
        if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
            raise ValueError(f"Expected matching [B, 3, H, W] tensors, got {tuple(pred.shape)}")

        batch_psnr: List[float] = []
        batch_ssim: List[float] = []
        batch_lpips: List[float] = []
        assert self._lpips_metric is not None

        for i in range(pred.shape[0]):
            p_i = pred[i : i + 1]
            t_i = target[i : i + 1]
            psnr_val, ssim_val = compute_psnr_ssim(
                p_i,
                t_i,
                crop_border=self.crop_border,
                test_y_channel=self.test_y_channel,
            )
            lpips_val = self._lpips_metric(p_i, t_i)

            self._psnr_values.append(psnr_val)
            self._ssim_values.append(ssim_val)
            self._lpips_values.append(lpips_val)
            batch_psnr.append(psnr_val)
            batch_ssim.append(ssim_val)
            batch_lpips.append(lpips_val)

        return {
            "psnr_db": float(np.mean(batch_psnr)),
            "ssim": float(np.mean(batch_ssim)),
            "lpips": float(np.mean(batch_lpips)),
        }

    def compute(self) -> Dict[str, Union[int, float]]:
        """Return aggregated dataset metrics matching `results/experiments.csv` columns."""
        count = len(self._psnr_values)
        if count == 0:
            raise RuntimeError("MetricsEvaluator.compute() called before any samples were evaluated.")
        return {
            "num_eval_images": count,
            "psnr_db": float(np.mean(self._psnr_values)),
            "ssim": float(np.mean(self._ssim_values)),
            "lpips": float(np.mean(self._lpips_values)),
        }
