"""Modular loss functions for Single-Image Deraining built around MSLKAD (ICIP 2026).

This module implements:
1. Exact baseline loss from Zeng et al. (IEEE ICIP 2026, MSLKAD):
       L_base(Y_hat, Y) = 1.0 * L_1(Y_hat, Y)
                        + 0.7 * L_VGG(Y_hat, Y)
                        + 0.15 * L_Lap(Y_hat, Y)
2. Directional spatial gradient regularization (`loss_edge`):
       L_edge_var  = L_base + lambda_edge * L_Sobel(Y_hat, Y)
3. Structural perceptual similarity regularization (`loss_ssim`):
       L_ssim_var  = L_base + lambda_ssim * (1 - MS-SSIM(clamp(Y_hat, 0, 1), Y))
4. Learned perceptual patch similarity regularization (`loss_lpips`):
       L_lpips_var = L_base + lambda_lpips * LPIPS(Y_hat, Y)
5. Hybrid edge + structural + perceptual formulation (`loss_hybrid`):
       L_hybrid    = L_base + lambda_edge * L_Sobel
                            + lambda_ssim * (1 - MS-SSIM)
                            + lambda_lpips * LPIPS
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    from pytorch_msssim import ms_ssim as _ext_ms_ssim
    from pytorch_msssim import ssim as _ext_ssim

    _HAS_PYTORCH_MSSSIM = True
except ImportError:
    _ext_ms_ssim = None
    _ext_ssim = None
    _HAS_PYTORCH_MSSSIM = False

try:
    import lpips as _lpips_pkg

    _HAS_LPIPS = True
except ImportError:
    _lpips_pkg = None
    _HAS_LPIPS = False


CANONICAL_LOSS_TYPES = ("baseline", "loss_edge", "loss_ssim", "loss_lpips", "loss_hybrid")

LOSS_TYPE_ALIASES: Dict[str, str] = {
    "baseline": "baseline",
    "icip2026_baseline": "baseline",
    "mslkad_baseline": "baseline",
    "loss_edge": "loss_edge",
    "edge": "loss_edge",
    "sobel": "loss_edge",
    "loss_ssim": "loss_ssim",
    "ssim": "loss_ssim",
    "ms_ssim": "loss_ssim",
    "loss_lpips": "loss_lpips",
    "lpips": "loss_lpips",
    "loss_hybrid": "loss_hybrid",
    "hybrid": "loss_hybrid",
}

# Canonical 5-scale MS-SSIM weights from Wang, Simoncelli & Bovik (2003)
_MS_SSIM_WEIGHTS: Tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def normalize_loss_type(loss_type: str) -> str:
    """Resolve user/CLI variant names into canonical loss identifiers."""
    key = loss_type.strip().lower()
    if key not in LOSS_TYPE_ALIASES:
        valid = ", ".join(sorted(LOSS_TYPE_ALIASES.keys()))
        raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected one of: {valid}")
    return LOSS_TYPE_ALIASES[key]


class CharbonnierLoss(nn.Module):
    """Smooth L1 / Charbonnier penalty: mean(sqrt((x - y)^2 + eps^2)).

    Matches `MSLKAD/loss/loss.py:CharbonnierLoss` with default `eps=1e-3`.
    """

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


class LaplacianEdgeLoss(nn.Module):
    """Isotropic 2nd-order Gaussian-Laplacian pyramid residual loss from MSLKAD.

    Reproduces `MSLKAD/loss/loss.py:EdgeLoss` identically while keeping the
    5x5 separable Gaussian kernel `[0.05, 0.25, 0.4, 0.25, 0.05]` device-agnostic
    via PyTorch buffers.
    """

    def __init__(self, channels: int = 3, eps: float = 1e-3) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        k_1d = torch.tensor([[0.05, 0.25, 0.4, 0.25, 0.05]], dtype=torch.float32)
        kernel_2d = torch.matmul(k_1d.t(), k_1d)  # [5, 5]
        kernel = kernel_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)  # [C, 1, 5, 5]
        self.register_buffer("kernel", kernel)
        self.penalty = CharbonnierLoss(eps=eps)

    def _conv_gauss(self, img: torch.Tensor) -> torch.Tensor:
        n_channels = img.shape[1]
        kernel = self.kernel.to(dtype=img.dtype, device=img.device)
        if kernel.shape[0] != n_channels:
            kernel = kernel[:1].repeat(n_channels, 1, 1, 1)
        kw, kh = kernel.shape[2], kernel.shape[3]
        padded = F.pad(img, (kw // 2, kw // 2, kh // 2, kh // 2), mode="replicate")
        return F.conv2d(padded, kernel, groups=n_channels)

    def laplacian_kernel(self, current: torch.Tensor) -> torch.Tensor:
        filtered = self._conv_gauss(current)
        down = filtered[:, :, ::2, ::2]
        upsampled = torch.zeros_like(filtered)
        upsampled[:, :, ::2, ::2] = down * 4.0
        filtered_up = self._conv_gauss(upsampled)
        return current - filtered_up

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.penalty(self.laplacian_kernel(pred), self.laplacian_kernel(target))


class VGGPerceptualLoss(nn.Module):
    """Feature-space MSE over early VGG19 layers matching MSLKAD's baseline loss.

    Follows `MSLKAD/loss/loss.py:PerceptualLoss`:
    - Uses VGG19 features `[:12]` (`conv1_1`, `relu1_2`, `relu2_1`, `relu2_2`, `relu3_1`).
    - Operates directly on RGB inputs in `[0, 1]` without extra ImageNet shift/scale,
      preserving strict compatibility with Zeng et al. (ICIP 2026).
    - Loads weights from `vgg_model_path` if provided and present on disk; otherwise
      falls back to `torchvision.models.VGG19_Weights.IMAGENET1K_V1` (`vgg19-dcbb9e9d.pth`)
      when `allow_auto_download=True`.
    """

    SELECTED_LAYERS: Dict[str, str] = {
        "0": "conv1_1",
        "3": "relu1_2",
        "6": "relu2_1",
        "8": "relu2_2",
        "11": "relu3_1",
    }

    def __init__(
        self,
        vgg_model_path: Optional[Union[str, Path]] = None,
        allow_auto_download: bool = True,
    ) -> None:
        super().__init__()
        vgg = self._load_vgg19(vgg_model_path=vgg_model_path, allow_auto_download=allow_auto_download)
        self.vgg_layers = vgg.features[:12].eval()
        for param in self.vgg_layers.parameters():
            param.requires_grad = False
        self.mse = nn.MSELoss()

    @staticmethod
    def _load_vgg19(
        vgg_model_path: Optional[Union[str, Path]],
        allow_auto_download: bool,
    ) -> nn.Module:
        candidate_paths: List[Path] = []
        if vgg_model_path is not None and str(vgg_model_path).strip():
            explicit = Path(vgg_model_path).expanduser()
            if explicit.is_file():
                vgg = models.vgg19(weights=None)
                state_dict = torch.load(explicit, map_location="cpu", weights_only=True)
                vgg.load_state_dict(state_dict, strict=True)
                return vgg
            candidate_paths.append(explicit)

        # Check standard local locations before downloading via torchvision
        default_locations = [
            Path("MSLKAD/pretrained/vgg19-dcbb9e9d.pth"),
            Path("MSLKAD/pretrained/vgg19.pth"),
            Path("pretrained/vgg19-dcbb9e9d.pth"),
            Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "vgg19-dcbb9e9d.pth",
        ]
        for candidate in default_locations:
            if candidate.is_file():
                vgg = models.vgg19(weights=None)
                state_dict = torch.load(candidate, map_location="cpu", weights_only=True)
                vgg.load_state_dict(state_dict, strict=True)
                return vgg

        if allow_auto_download:
            return models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)

        searched = ", ".join(str(p) for p in (candidate_paths + default_locations))
        raise FileNotFoundError(
            f"Pretrained VGG19 state_dict not found ({searched}) and allow_auto_download=False."
        )

    def train(self, mode: bool = True) -> "VGGPerceptualLoss":
        """Keep frozen VGG19 feature extractor permanently in eval mode."""
        super().train(False)
        self.vgg_layers.eval()
        return self

    def _extract_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        for name, module in self.vgg_layers._modules.items():
            x = F.relu(x, inplace=False) if isinstance(module, nn.ReLU) else module(x)
            if name in self.SELECTED_LAYERS:
                feats.append(x)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_feats = self._extract_features(pred)
        with torch.no_grad():
            target_feats = self._extract_features(target)
        return sum(self.mse(p, t) for p, t in zip(pred_feats, target_feats)) / len(target_feats)


class SobelGradientLoss(nn.Module):
    """First-order directional spatial gradient loss (Sobel grad_x, grad_y).

    Complements MSLKAD's isotropic 2nd-order Laplacian loss with oriented 1st-order
    horizontal and vertical derivatives, directly penalizing residual rain-streak
    edges and structural blurring along both spatial axes:

        L_Sobel(Y_hat, Y) = phi(grad_x(Y_hat), grad_x(Y))
                          + phi(grad_y(Y_hat), grad_y(Y))

    where `grad_x`, `grad_y` use 3x3 Sobel kernels normalized by 1/4 so gradient
    magnitudes remain matched to `[0, 1]` finite pixel differences, and `phi` is L1
    (default) or Charbonnier penalty.
    """

    def __init__(self, penalty: str = "l1", eps: float = 1e-3) -> None:
        super().__init__()
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 4.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ) / 4.0
        # Shape [1, 1, 3, 3]; expanded dynamically across channels in forward
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

        penalty_key = penalty.strip().lower()
        if penalty_key == "l1":
            self.criterion: nn.Module = nn.L1Loss()
        elif penalty_key == "charbonnier":
            self.criterion = CharbonnierLoss(eps=eps)
        else:
            raise ValueError(f"Unsupported Sobel penalty '{penalty}'. Choose 'l1' or 'charbonnier'.")

    def compute_gradients(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        channels = img.shape[1]
        kx = self.sobel_x.to(dtype=img.dtype, device=img.device).repeat(channels, 1, 1, 1)
        ky = self.sobel_y.to(dtype=img.dtype, device=img.device).repeat(channels, 1, 1, 1)
        padded = F.pad(img, (1, 1, 1, 1), mode="replicate")
        grad_x = F.conv2d(padded, kx, groups=channels)
        grad_y = F.conv2d(padded, ky, groups=channels)
        return grad_x, grad_y

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_gx, pred_gy = self.compute_gradients(pred)
        with torch.no_grad():
            tgt_gx, tgt_gy = self.compute_gradients(target)
        return self.criterion(pred_gx, tgt_gx) + self.criterion(pred_gy, tgt_gy)


def _create_gaussian_window_2d(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g_1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g_1d = g_1d / g_1d.sum()
    g_2d = torch.outer(g_1d, g_1d)
    return g_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def _fallback_ssim_components(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable pure-PyTorch SSIM & contrast-structure sensitivity per batch item."""
    channels = x.shape[1]
    win = _create_gaussian_window_2d(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    y_pad = F.pad(y, (pad, pad, pad, pad), mode="replicate")

    mu_x = F.conv2d(x_pad, win, groups=channels)
    mu_y = F.conv2d(y_pad, win, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = torch.clamp(F.conv2d(x_pad * x_pad, win, groups=channels) - mu_x_sq, min=0.0)
    sigma_y_sq = torch.clamp(F.conv2d(y_pad * y_pad, win, groups=channels) - mu_y_sq, min=0.0)
    sigma_xy = F.conv2d(x_pad * y_pad, win, groups=channels) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    cs_map = (2.0 * sigma_xy + c2) / (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = ((2.0 * mu_xy + c1) / (mu_x_sq + mu_y_sq + c1)) * cs_map

    # Average over C, H, W -> shape [B]
    return ssim_map.flatten(1).mean(dim=1), cs_map.flatten(1).mean(dim=1)


def _fallback_ms_ssim(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int,
    weights: Sequence[float],
    data_range: float = 1.0,
) -> torch.Tensor:
    """Differentiable pure-PyTorch MS-SSIM matching Wang et al. (2003)."""
    w_tensor = torch.tensor(weights, dtype=x.dtype, device=x.device)
    w_tensor = w_tensor / w_tensor.sum()
    mcs_list: List[torch.Tensor] = []
    ssim_val = x.new_zeros(x.shape[0])

    cur_x, cur_y = x, y
    num_scales = len(weights)
    for idx in range(num_scales):
        ssim_val, cs_val = _fallback_ssim_components(
            cur_x, cur_y, window_size=window_size, sigma=1.5, data_range=data_range
        )
        mcs_list.append(torch.relu(cs_val))
        if idx < num_scales - 1:
            cur_x = F.avg_pool2d(cur_x, kernel_size=2, stride=2)
            cur_y = F.avg_pool2d(cur_y, kernel_size=2, stride=2)

    ssim_val = torch.relu(ssim_val)
    eps = 1e-8
    if num_scales == 1:
        return ssim_val.mean()
    mcs_stack = torch.stack(mcs_list[:-1], dim=0)  # [M-1, B]
    ms_prod = torch.prod((mcs_stack + eps) ** w_tensor[:-1].unsqueeze(1), dim=0)
    ms_val = ms_prod * ((ssim_val + eps) ** w_tensor[-1])
    return ms_val.mean()


class StructuralSSIMLoss(nn.Module):
    """Differentiable structural loss: `1 - MS-SSIM(pred, target)` or `1 - SSIM(pred, target)`.

    Handles MSLKAD's default `128x128` training patches seamlessly:
    - Standard 5-scale MS-SSIM with `win_size=11` requires `min(H, W) > 160`.
    - When `min(H, W) <= 160` (e.g., `128x128` patches), this module automatically
      adapts `win_size` (e.g., `win_size=7` on `128x128`, preserving all 5 canonical
      MS-SSIM scales since `128 / 2^4 = 8 >= 7`) or trims scales for tiny debug patches.
    - Predictions are clamped to `[0, data_range]` prior to luminance/contrast variance
      computation to guarantee numerical stability during early training iterations.
    """

    def __init__(
        self,
        mode: str = "ms_ssim",
        data_range: float = 1.0,
        win_size: int = 11,
    ) -> None:
        super().__init__()
        mode_key = mode.strip().lower()
        if mode_key not in ("ms_ssim", "ssim"):
            raise ValueError(f"mode must be 'ms_ssim' or 'ssim', got '{mode}'.")
        if win_size < 3 or win_size % 2 == 0:
            raise ValueError(f"win_size must be an odd integer >= 3, got {win_size}.")
        self.mode = mode_key
        self.data_range = float(data_range)
        self.win_size = int(win_size)

    def _resolve_ms_ssim_params(self, min_hw: int) -> Tuple[int, List[float]]:
        """Select a valid (win_size, scale_weights) pair for input spatial resolution."""
        # Prefer requested win_size (11) if image is > (win_size - 1) * 16 (i.e. >= 161)
        for candidate_win in (self.win_size, 7, 5, 3):
            if candidate_win > self.win_size:
                continue
            if min_hw > (candidate_win - 1) * (2 ** (len(_MS_SSIM_WEIGHTS) - 1)):
                return candidate_win, list(_MS_SSIM_WEIGHTS)

        # For very small synthetic/unit-test patches (e.g., 32x32 or 64x64), trim scales
        win = min(7, min_hw if min_hw % 2 == 1 else max(3, min_hw - 1))
        max_scales = 1
        while max_scales < len(_MS_SSIM_WEIGHTS) and min_hw > (win - 1) * (2 ** max_scales):
            max_scales += 1
        trimmed = list(_MS_SSIM_WEIGHTS[:max_scales])
        total_w = sum(trimmed)
        return win, [w / total_w for w in trimmed]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_clamped = torch.clamp(pred.float(), 0.0, self.data_range)
        target_clamped = torch.clamp(target.float(), 0.0, self.data_range)
        min_hw = min(pred_clamped.shape[-2], pred_clamped.shape[-1])

        if self.mode == "ssim":
            win = min(self.win_size, min_hw if min_hw % 2 == 1 else max(3, min_hw - 1))
            if _HAS_PYTORCH_MSSSIM:
                score = _ext_ssim(
                    pred_clamped,
                    target_clamped,
                    data_range=self.data_range,
                    size_average=True,
                    win_size=win,
                )
            else:
                ssim_vec, _ = _fallback_ssim_components(
                    pred_clamped, target_clamped, window_size=win, data_range=self.data_range
                )
                score = ssim_vec.mean()
            return 1.0 - score

        win, weights = self._resolve_ms_ssim_params(min_hw)
        if len(weights) == 1:
            if _HAS_PYTORCH_MSSSIM:
                score = _ext_ssim(
                    pred_clamped,
                    target_clamped,
                    data_range=self.data_range,
                    size_average=True,
                    win_size=win,
                )
            else:
                ssim_vec, _ = _fallback_ssim_components(
                    pred_clamped, target_clamped, window_size=win, data_range=self.data_range
                )
                score = ssim_vec.mean()
            return 1.0 - score

        if _HAS_PYTORCH_MSSSIM:
            score = _ext_ms_ssim(
                pred_clamped,
                target_clamped,
                data_range=self.data_range,
                size_average=True,
                win_size=win,
                weights=weights,
            )
        else:
            score = _fallback_ms_ssim(
                pred_clamped,
                target_clamped,
                window_size=win,
                weights=weights,
                data_range=self.data_range,
            )
        return 1.0 - score


class LPIPSPerceptualLoss(nn.Module):
    """Differentiable Learned Perceptual Image Patch Similarity (LPIPS) training loss.

    Computes calibrated deep feature distance (Zhang et al., CVPR 2018) using a frozen
    pretrained backbone (`net='alex'` by default, or `'vgg'` / `'squeeze'`).

    Design notes:
    - Uses straight-through clamping to `[0, 1]` before rescaling to `[-1, 1]`,
      guaranteeing valid LPIPS input bounds without zeroing gradients if raw network
      predictions slightly overshoot `[0, 1]` early in optimization.
    - Keeps the LPIPS backbone permanently in `.eval()` mode with frozen parameters
      while allowing gradients to backpropagate into `pred`.
    """

    def __init__(self, net: str = "alex") -> None:
        super().__init__()
        if not _HAS_LPIPS:
            raise ImportError(
                "Package 'lpips' is required for `loss_lpips` / LPIPS regularization. "
                "Install it in the active environment with: pip install lpips>=0.1.4"
            )
        net_key = net.strip().lower()
        if net_key not in ("alex", "vgg", "squeeze"):
            raise ValueError(f"lpips net must be 'alex', 'vgg', or 'squeeze', got '{net}'.")
        self.net_name = net_key
        self.lpips_fn = _lpips_pkg.LPIPS(net=net_key, verbose=False).eval()
        for param in self.lpips_fn.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True) -> "LPIPSPerceptualLoss":
        """Keep frozen LPIPS backbone permanently in eval mode."""
        super().train(False)
        self.lpips_fn.eval()
        return self

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim != 4 or pred.shape[1] != 3:
            raise ValueError(f"LPIPSPerceptualLoss expects [B, 3, H, W] RGB tensors, got {tuple(pred.shape)}")
        pred_f = pred.float()
        # Straight-through clamp to [0, 1] -> rescale to [-1, 1]
        pred_clamped = pred_f + (torch.clamp(pred_f, 0.0, 1.0) - pred_f).detach()
        tgt_clamped = torch.clamp(target.float(), 0.0, 1.0).detach()

        pred_norm = 2.0 * pred_clamped - 1.0
        tgt_norm = 2.0 * tgt_clamped - 1.0
        dist = self.lpips_fn(pred_norm, tgt_norm)
        return dist.mean()


class DerainingCompositeLoss(nn.Module):
    """Unified loss wrapper for MSLKAD baseline and proposed ICIP 2026 ablations.

    Formulations:
    - `baseline`:
        L = w_l1 * L1 + w_vgg * L_VGG + w_lap * L_Lap
        (MSLKAD defaults: w_l1=1.0, w_vgg=0.7, w_lap=0.15)
    - `loss_edge`:
        L = L_base + lambda_edge * L_Sobel
    - `loss_ssim`:
        L = L_base + lambda_ssim * (1 - MS-SSIM)
    - `loss_lpips`:
        L = L_base + lambda_lpips * L_LPIPS
    - `loss_hybrid`:
        L = L_base + lambda_edge * L_Sobel + lambda_ssim * (1 - MS-SSIM) + lambda_lpips * L_LPIPS
        (by default combines edge + structural + LPIPS; set `include_lpips_in_hybrid=False`
        or `lambda_lpips=0.0` to restrict hybrid to edge + MS-SSIM only).

    Attributes:
        last_metrics (Dict[str, float]): Detached scalar breakdown from the latest
            forward pass (`l1`, `vgg`, `laplacian_edge`, `base_total`,
            `sobel_edge`, `ssim_loss`, `lpips_loss`, `total`).
    """

    def __init__(
        self,
        loss_type: str = "baseline",
        lambda_weight: float = 0.1,
        *,
        lambda_edge: Optional[float] = None,
        lambda_ssim: Optional[float] = None,
        lambda_lpips: Optional[float] = None,
        include_lpips_in_hybrid: bool = True,
        lpips_net: str = "alex",
        base_l1_weight: float = 1.0,
        base_vgg_weight: float = 0.7,
        base_lap_weight: float = 0.15,
        structural_mode: str = "ms_ssim",
        sobel_penalty: str = "l1",
        vgg_model_path: Optional[Union[str, Path]] = None,
        use_vgg: bool = True,
        allow_vgg_download: bool = True,
    ) -> None:
        super().__init__()
        self.loss_type = normalize_loss_type(loss_type)
        self.lambda_weight = float(lambda_weight)
        if self.lambda_weight < 0.0:
            raise ValueError(f"lambda_weight must be >= 0, got {lambda_weight}")

        # Resolve active regularization weights according to variant
        if self.loss_type == "baseline":
            self.lambda_edge = 0.0
            self.lambda_ssim = 0.0
            self.lambda_lpips = 0.0
        elif self.loss_type == "loss_edge":
            self.lambda_edge = float(self.lambda_weight if lambda_edge is None else lambda_edge)
            self.lambda_ssim = 0.0
            self.lambda_lpips = 0.0
        elif self.loss_type == "loss_ssim":
            self.lambda_edge = 0.0
            self.lambda_ssim = float(self.lambda_weight if lambda_ssim is None else lambda_ssim)
            self.lambda_lpips = 0.0
        elif self.loss_type == "loss_lpips":
            self.lambda_edge = 0.0
            self.lambda_ssim = 0.0
            self.lambda_lpips = float(self.lambda_weight if lambda_lpips is None else lambda_lpips)
        elif self.loss_type == "loss_hybrid":
            self.lambda_edge = float(self.lambda_weight if lambda_edge is None else lambda_edge)
            self.lambda_ssim = float(self.lambda_weight if lambda_ssim is None else lambda_ssim)
            default_hybrid_lpips = self.lambda_weight if include_lpips_in_hybrid else 0.0
            self.lambda_lpips = float(default_hybrid_lpips if lambda_lpips is None else lambda_lpips)

        self.base_l1_weight = float(base_l1_weight)
        self.base_vgg_weight = float(base_vgg_weight) if use_vgg else 0.0
        self.base_lap_weight = float(base_lap_weight)
        self.structural_mode = structural_mode
        self.lpips_net = lpips_net

        # MSLKAD base components
        self.l1_criterion = nn.L1Loss()
        self.lap_edge_criterion = LaplacianEdgeLoss()
        self.vgg_criterion: Optional[VGGPerceptualLoss] = None
        if self.base_vgg_weight > 0.0:
            self.vgg_criterion = VGGPerceptualLoss(
                vgg_model_path=vgg_model_path,
                allow_auto_download=allow_vgg_download,
            )

        # Proposed directional gradient / structural / learned perceptual components
        self.sobel_criterion: Optional[SobelGradientLoss] = (
            SobelGradientLoss(penalty=sobel_penalty) if self.lambda_edge > 0.0 else None
        )
        self.ssim_criterion: Optional[StructuralSSIMLoss] = (
            StructuralSSIMLoss(mode=structural_mode, data_range=1.0)
            if self.lambda_ssim > 0.0
            else None
        )
        self.lpips_criterion: Optional[LPIPSPerceptualLoss] = (
            LPIPSPerceptualLoss(net=lpips_net)
            if self.lambda_lpips > 0.0
            else None
        )

        self.last_metrics: Dict[str, float] = {}

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if pred.shape != target.shape:
            raise ValueError(f"Prediction/target shape mismatch: {pred.shape} vs {target.shape}")

        zero = pred.new_zeros(())
        loss_l1 = self.l1_criterion(pred, target)
        loss_lap = self.lap_edge_criterion(pred, target) if self.base_lap_weight > 0.0 else zero
        loss_vgg = (
            self.vgg_criterion(pred, target)
            if (self.vgg_criterion is not None and self.base_vgg_weight > 0.0)
            else zero
        )

        loss_base = (
            self.base_l1_weight * loss_l1
            + self.base_vgg_weight * loss_vgg
            + self.base_lap_weight * loss_lap
        )

        loss_sobel = (
            self.sobel_criterion(pred, target)
            if (self.sobel_criterion is not None and self.lambda_edge > 0.0)
            else zero
        )
        loss_ssim = (
            self.ssim_criterion(pred, target)
            if (self.ssim_criterion is not None and self.lambda_ssim > 0.0)
            else zero
        )
        loss_lpips = (
            self.lpips_criterion(pred, target)
            if (self.lpips_criterion is not None and self.lambda_lpips > 0.0)
            else zero
        )

        total_loss = (
            loss_base
            + self.lambda_edge * loss_sobel
            + self.lambda_ssim * loss_ssim
            + self.lambda_lpips * loss_lpips
        )

        self.last_metrics = {
            "l1": float(loss_l1.detach()),
            "vgg": float(loss_vgg.detach()),
            "laplacian_edge": float(loss_lap.detach()),
            "base_total": float(loss_base.detach()),
            "sobel_edge": float(loss_sobel.detach()),
            "ssim_loss": float(loss_ssim.detach()),
            "lpips_loss": float(loss_lpips.detach()),
            "total": float(total_loss.detach()),
        }

        if return_dict:
            components = {
                "l1": loss_l1,
                "vgg": loss_vgg,
                "laplacian_edge": loss_lap,
                "base_total": loss_base,
                "sobel_edge": loss_sobel,
                "ssim_loss": loss_ssim,
                "lpips_loss": loss_lpips,
                "total": total_loss,
            }
            return total_loss, components
        return total_loss


def build_loss(
    loss_type: str = "baseline",
    lambda_weight: float = 0.1,
    *,
    device: Optional[Union[str, torch.device]] = None,
    **kwargs,
) -> DerainingCompositeLoss:
    """Factory helper to instantiate and place a `DerainingCompositeLoss` on `device`."""
    criterion = DerainingCompositeLoss(
        loss_type=loss_type,
        lambda_weight=lambda_weight,
        **kwargs,
    )
    if device is not None:
        criterion = criterion.to(torch.device(device))
    return criterion
