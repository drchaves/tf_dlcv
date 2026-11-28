"""Clean, non-invasive adapter around the official Easesgr/MSLKAD (ICIP 2026) codebase.

Responsibilities:
- Deterministically seed Python, NumPy, and PyTorch/CUDA (`seed=42`).
- Load MSLKAD YAML configurations (`default.yaml` / `spa.yaml`), instantiate the
  exact `MSLKAD` network without modifying files inside `MSLKAD/`, and initialize
  AdamW + CosineAnnealingLR schedules matching Zeng et al. (IEEE ICIP 2026).
- Strictly load/save checkpoints in the native MSLKAD dictionary format so our
  trained checkpoints remain 100% compatible with `MSLKAD/test.py`.
- Provide flexible paired deraining datasets supporting both native `LR/`+`HR/`
  layouts and common benchmark conventions (`rain`/`norain`, `input`/`target`,
  `rain-001` <-> `norain-001` stems), deterministic `--subset-size` slicing, and
  a synthetic rain-streak generator exclusively for `--dry-run` validation.
"""

from __future__ import annotations

import copy
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MSLKAD_ROOT = PROJECT_ROOT / "MSLKAD"

if not MSLKAD_ROOT.is_dir():
    raise FileNotFoundError(
        f"Expected official MSLKAD repository at '{MSLKAD_ROOT}'. "
        "Clone https://github.com/Easesgr/MSLKAD into MSLKAD/."
    )

if str(MSLKAD_ROOT) not in sys.path:
    sys.path.insert(0, str(MSLKAD_ROOT))

# Imports from unmodified Easesgr/MSLKAD modules
from model import get_models as mslkad_get_models  # noqa: E402
from util.checkpoint import (  # noqa: E402
    load_weights as mslkad_load_weights,
    read_checkpoint as mslkad_read_checkpoint,
    unwrap_model as mslkad_unwrap_model,
)
from util.data_util import augment_pair as mslkad_augment_pair  # noqa: E402
from util.image_io import (  # noqa: E402
    IMAGE_EXTENSIONS,
    image_tensor as mslkad_image_tensor,
    read_rgb as mslkad_read_rgb,
    save_tensor as mslkad_save_tensor,
)
from util.inference import forward_image as mslkad_forward_image  # noqa: E402
from util.optimizer_scheduler import (  # noqa: E402
    initialize_optimizer as mslkad_initialize_optimizer,
    initialize_scheduler as mslkad_initialize_scheduler,
)
from util.sys_util import AttrDict, merge_dict, read_yaml  # noqa: E402


# Common paired directory folder conventions in single-image deraining benchmarks
_CANDIDATE_SUBDIR_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("LR", "HR"),
    ("input", "target"),
    ("input", "gt"),
    ("rain", "norain"),
    ("rainy", "clean"),
    ("rainy", "gt"),
    ("data", "gt"),
)


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch/CUDA for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def load_mslkad_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> AttrDict:
    """Load `MSLKAD/configs/default.yaml` and apply optional nested overrides."""
    default_yaml = MSLKAD_ROOT / "configs" / "default.yaml"
    cfg = read_yaml(str(default_yaml))
    if config_path is not None:
        extra_cfg = read_yaml(str(Path(config_path).expanduser()))
        merge_dict(cfg, extra_cfg)
    if overrides:
        merge_dict(cfg, copy.deepcopy(overrides))
    return AttrDict(cfg)


def build_mslkad_model(
    config: Optional[AttrDict] = None,
    *,
    pretrained_weights: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    tiny_debug_arch: bool = False,
) -> Tuple[nn.Module, AttrDict]:
    """Instantiate the MSLKAD network (and optionally load strict pretrained weights).

    Args:
        config: MSLKAD `AttrDict` configuration; loads `default.yaml` when `None`.
        pretrained_weights: Optional `.pt`/`.pth` checkpoint loaded strictly via MSLKAD.
        device: Target PyTorch device.
        tiny_debug_arch: ONLY for ultra-fast `--dry-run` smoke checks when requested;
            uses `n_resgroups=2, n_resblocks=2, n_feats=36` (divisible by 3 for MLA).
            All real experiments keep `tiny_debug_arch=False` (official 4x9x180).
    """
    cfg = copy.deepcopy(config) if config is not None else load_mslkad_config()
    if tiny_debug_arch:
        cfg["model"]["MSLKAD"]["model_args"]["n_resgroups"] = 2
        cfg["model"]["MSLKAD"]["model_args"]["n_resblocks"] = 2
        cfg["model"]["MSLKAD"]["model_args"]["n_feats"] = 36

    model = mslkad_get_models(cfg)["MSLKAD"]
    if pretrained_weights is not None and str(pretrained_weights).strip():
        mslkad_load_weights(model, Path(pretrained_weights).expanduser())

    if device is not None:
        model = model.to(torch.device(device))
    return model, cfg


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: AttrDict,
    total_iterations: int,
    *,
    lr_override: Optional[float] = None,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Build MSLKAD's AdamW optimizer and CosineAnnealingLR scheduler."""
    cfg = copy.deepcopy(config)
    cfg["train"]["max_iter"] = max(1, int(total_iterations))
    if lr_override is not None:
        cfg["model"]["MSLKAD"]["optim_args"]["lr"] = float(lr_override)
    cfg_attr = AttrDict(cfg)

    optimizer = mslkad_initialize_optimizer(cfg_attr, model, "MSLKAD")
    scheduler = mslkad_initialize_scheduler(cfg_attr, optimizer, "MSLKAD")
    return optimizer, scheduler


def save_mslkad_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    *,
    step: int,
    epoch: int,
    loss_value: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    best_psnr: float = float("-inf"),
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save checkpoint in MSLKAD-compatible nested `models['MSLKAD']` format."""
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = mslkad_unwrap_model(model)
    cpu_state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}

    payload: Dict[str, Any] = {
        "step": int(step),
        "epoch": int(epoch),
        "loss": [float(loss_value)],
        "models": {"MSLKAD": cpu_state},
        "trainer_state": {"best_psnr": float(best_psnr)},
    }
    if optimizer is not None:
        payload["optimizers"] = {"MSLKAD": optimizer.state_dict()}
        payload["optimizer_types"] = {"MSLKAD": type(optimizer).__name__}
    if scheduler is not None:
        payload["schedulers"] = {"MSLKAD": scheduler.state_dict()}
        payload["scheduler_types"] = {"MSLKAD": type(scheduler).__name__}
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    return out_path


def load_mslkad_checkpoint(
    model: nn.Module,
    path: Union[str, Path],
) -> Dict[str, Any]:
    """Strictly load model weights from a saved checkpoint and return its metadata."""
    ckpt = mslkad_read_checkpoint(path)
    mslkad_load_weights(model, path)
    return dict(ckpt) if isinstance(ckpt, dict) else {}


def _canonical_stem(stem: str) -> str:
    """Normalize common Rain100L/Rain100H/Rain1200 filename stems for pairing."""
    s = stem.strip()
    # Handle prefixes such as rain-001 / norain-001 / rainy_001 / clean_001
    s = re.sub(r"^(no[-_]?rain|rainy|rain|clean|gt|input|target)[-_]?", "", s, flags=re.IGNORECASE)
    # Handle Rain100H/L x2 suffixes such as 001x2 -> 001 when clean is 001
    s = re.sub(r"x2$", "", s, flags=re.IGNORECASE)
    return s or stem


def resolve_paired_split_dirs(split_root: Union[str, Path]) -> Tuple[Path, Path]:
    """Detect `(rainy_dir, clean_dir)` inside a split directory (`train` or `test`)."""
    root = Path(split_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {root}")

    for rainy_sub, clean_sub in _CANDIDATE_SUBDIR_PAIRS:
        r_dir = root / rainy_sub
        c_dir = root / clean_sub
        if r_dir.is_dir() and c_dir.is_dir():
            return r_dir, c_dir

    # Case-insensitive fallback scan
    subdirs = {p.name.lower(): p for p in root.iterdir() if p.is_dir()}
    for rainy_sub, clean_sub in _CANDIDATE_SUBDIR_PAIRS:
        if rainy_sub.lower() in subdirs and clean_sub.lower() in subdirs:
            return subdirs[rainy_sub.lower()], subdirs[clean_sub.lower()]

    expected = ", ".join(f"{a}/{b}" for a, b in _CANDIDATE_SUBDIR_PAIRS)
    raise FileNotFoundError(
        f"Could not find paired subdirectories under '{root}'. Expected one of: {expected}"
    )


def discover_image_pairs(rainy_dir: Union[str, Path], clean_dir: Union[str, Path]) -> List[Tuple[Path, Path]]:
    """Match rainy and clean images strictly by exact stem or normalized deraining stem."""
    r_dir = Path(rainy_dir).expanduser()
    c_dir = Path(clean_dir).expanduser()
    rainy_files = sorted(p for p in r_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    clean_files = sorted(p for p in c_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not rainy_files or not clean_files:
        raise ValueError(f"Empty image folder(s): rainy={len(rainy_files)} ({r_dir}), clean={len(clean_files)} ({c_dir})")

    exact_clean = {p.stem: p for p in clean_files}
    if all(p.stem in exact_clean for p in rainy_files):
        return [(p, exact_clean[p.stem]) for p in rainy_files]

    canon_clean: Dict[str, Path] = {}
    for p in clean_files:
        key = _canonical_stem(p.stem)
        if key in canon_clean:
            raise ValueError(f"Ambiguous normalized clean stem '{key}': {canon_clean[key]} vs {p}")
        canon_clean[key] = p

    pairs: List[Tuple[Path, Path]] = []
    missing: List[str] = []
    for r_path in rainy_files:
        key = _canonical_stem(r_path.stem)
        if key in canon_clean:
            pairs.append((r_path, canon_clean[key]))
        else:
            missing.append(r_path.name)

    if missing:
        raise ValueError(
            f"Could not pair {len(missing)} rainy images in '{r_dir}' with '{c_dir}' "
            f"(examples: {missing[:5]})."
        )
    return pairs


class PairedDerainingDataset(Dataset):
    """Paired single-image deraining dataset reusing MSLKAD's augmentation & I/O."""

    def __init__(
        self,
        split_root: Union[str, Path],
        *,
        is_train: bool = True,
        patch_size: int = 128,
        subset_size: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.split_root = Path(split_root).expanduser()
        self.rainy_dir, self.clean_dir = resolve_paired_split_dirs(self.split_root)
        all_pairs = discover_image_pairs(self.rainy_dir, self.clean_dir)

        if subset_size is not None and subset_size > 0 and subset_size < len(all_pairs):
            rng = random.Random(seed)
            indices = sorted(rng.sample(range(len(all_pairs)), k=subset_size))
            all_pairs = [all_pairs[i] for i in indices]

        self.pairs = all_pairs
        self.is_train = bool(is_train)
        self.patch_size = int(patch_size)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        lr_path, gt_path = self.pairs[index]
        lr_img = mslkad_read_rgb(lr_path)
        gt_img = mslkad_read_rgb(gt_path)
        if lr_img.size != gt_img.size:
            raise ValueError(f"Mismatched image sizes: {lr_path} {lr_img.size} vs {gt_path} {gt_img.size}")

        if self.is_train:
            return mslkad_augment_pair(lr_img, gt_img, self.patch_size)
        return mslkad_image_tensor(lr_img), mslkad_image_tensor(gt_img), lr_path.name


def resolve_dataset_splits(data_root: Union[str, Path]) -> Tuple[Path, Path]:
    """Locate `(train_dir, eval_dir)` under `data_root`."""
    root = Path(data_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory not found: {root}")

    train_candidates = ["train", "Train", "training"]
    eval_candidates = ["test", "val", "Test", "Val", "valid", "evaluation"]

    train_dir = next((root / c for c in train_candidates if (root / c).is_dir()), None)
    eval_dir = next((root / c for c in eval_candidates if (root / c).is_dir()), None)

    if train_dir is None or eval_dir is None:
        raise FileNotFoundError(
            f"Expected train/ and test/ (or val/) folders inside '{root}'. "
            f"Found: {[p.name for p in root.iterdir() if p.is_dir()]}"
        )
    return train_dir, eval_dir


def build_dataloaders(
    data_root: Union[str, Path],
    *,
    patch_size: int = 128,
    batch_size: int = 8,
    num_workers: int = 4,
    train_subset_size: Optional[int] = None,
    eval_subset_size: Optional[int] = None,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """Create deterministic train and evaluation PyTorch DataLoaders."""
    train_dir, eval_dir = resolve_dataset_splits(data_root)
    train_ds = PairedDerainingDataset(
        train_dir,
        is_train=True,
        patch_size=patch_size,
        subset_size=train_subset_size,
        seed=seed,
    )
    eval_ds = PairedDerainingDataset(
        eval_dir,
        is_train=False,
        patch_size=patch_size,
        subset_size=eval_subset_size,
        seed=seed,
    )

    effective_bs = min(int(batch_size), len(train_ds))
    if effective_bs < 1:
        raise ValueError("Training dataset is empty.")

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=effective_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(len(train_ds) >= effective_bs),
        worker_init_fn=_seed_worker,
        generator=gen,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, eval_loader


def _synthesize_rain_streaks_on_rgb(
    clean_uint8: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render multi-scale oriented rain streaks + mild atmospheric veiling on an RGB image."""
    h, w, _ = clean_uint8.shape
    clean_f = clean_uint8.astype(np.float32) / 255.0
    streak_accum = np.zeros((h, w), dtype=np.float32)

    angle_deg = float(rng.uniform(-22.0, 22.0))
    for length, density, intensity in ((15, 0.008, 0.35), (27, 0.004, 0.50)):
        noise = np.zeros((h, w), dtype=np.float32)
        num_drops = max(8, int(h * w * density))
        ys = rng.integers(0, h, size=num_drops)
        xs = rng.integers(0, w, size=num_drops)
        noise[ys, xs] = rng.uniform(0.5, 1.0, size=num_drops).astype(np.float32)

        # Build directional motion-blur kernel for oriented rain streaks
        ksize = length
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[:, ksize // 2] = 1.0
        rot_mat = cv2.getRotationMatrix2D((ksize / 2.0, ksize / 2.0), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot_mat, (ksize, ksize))
        kernel /= max(float(kernel.sum()), 1e-6)

        streaks = cv2.filter2D(noise, -1, kernel)
        streaks = cv2.GaussianBlur(streaks, (3, 3), 0.7)
        if streaks.max() > 1e-6:
            streaks = streaks / streaks.max()
        streak_accum = np.clip(streak_accum + intensity * streaks, 0.0, 1.0)

    # Screen-like rain blending + light atmospheric veil
    streak_rgb = streak_accum[..., None]
    rainy_f = 1.0 - (1.0 - clean_f) * (1.0 - 0.75 * streak_rgb)
    rainy_f = np.clip(0.95 * rainy_f + 0.05 * 0.85, 0.0, 1.0)
    return np.rint(rainy_f * 255.0).astype(np.uint8)


def ensure_smoke_dataset(
    target_root: Union[str, Path],
    *,
    num_train: int = 8,
    num_test: int = 4,
    image_size: int = 160,
    seed: int = 42,
    source_clean_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Create a deterministic paired `LR/HR` synthetic rain dataset for `--dry-run` checks.

    If `source_clean_dir` (or local natural images) exists, crops real natural textures;
    otherwise generates structured geometric + frequency test scenes with sharp edges.
    """
    root = Path(target_root).expanduser()
    train_lr, train_hr = root / "train" / "LR", root / "train" / "HR"
    test_lr, test_hr = root / "test" / "LR", root / "test" / "HR"

    if (
        train_lr.is_dir()
        and test_lr.is_dir()
        and len(list(train_lr.glob("*.png"))) >= num_train
        and len(list(test_lr.glob("*.png"))) >= num_test
    ):
        return root

    for folder in (train_lr, train_hr, test_lr, test_hr):
        folder.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    natural_files: List[Path] = []
    candidate_clean_dirs = [
        Path(source_clean_dir).expanduser() if source_clean_dir else None,
        Path.home() / "Downloads" / "clic2020_professional_train" / "professional_train_2020",
        Path.home() / "Downloads" / "clic2020_professional_train",
    ]
    for cdir in candidate_clean_dirs:
        if cdir is not None and cdir.is_dir():
            found = sorted(p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if found:
                natural_files = found
                break

    def _make_clean_patch(idx: int) -> np.ndarray:
        if natural_files:
            img_path = natural_files[idx % len(natural_files)]
            with Image.open(img_path) as im:
                rgb = np.array(im.convert("RGB"))
            h, w, _ = rgb.shape
            if h >= image_size and w >= image_size:
                y0 = int(rng.integers(0, h - image_size + 1))
                x0 = int(rng.integers(0, w - image_size + 1))
                return rgb[y0 : y0 + image_size, x0 : x0 + image_size]
            return cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)

        # Procedural structured scene with crisp edges, color gradients & fine textures
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, image_size, dtype=np.float32),
            np.linspace(0.0, 1.0, image_size, dtype=np.float32),
            indexing="ij",
        )
        base = np.stack(
            [
                0.25 + 0.45 * yy + 0.10 * np.sin(2.0 * np.pi * 6.0 * xx),
                0.30 + 0.40 * xx + 0.10 * np.cos(2.0 * np.pi * 5.0 * yy),
                0.55 - 0.25 * yy + 0.10 * np.sin(2.0 * np.pi * 4.0 * (xx + yy)),
            ],
            axis=-1,
        )
        canvas = np.clip(base * 255.0, 0.0, 255.0).astype(np.uint8)
        for _ in range(5):
            pt1 = (int(rng.integers(8, image_size - 24)), int(rng.integers(8, image_size - 24)))
            pt2 = (int(rng.integers(pt1[0] + 10, image_size - 4)), int(rng.integers(pt1[1] + 10, image_size - 4)))
            color = tuple(int(c) for c in rng.integers(30, 235, size=3))
            cv2.rectangle(canvas, pt1, pt2, color, thickness=-1)
        return canvas

    total = num_train + num_test
    for idx in range(total):
        clean_rgb = _make_clean_patch(idx)
        rainy_rgb = _synthesize_rain_streaks_on_rgb(clean_rgb, rng)
        stem = f"{idx + 1:04d}.png"
        if idx < num_train:
            Image.fromarray(clean_rgb).save(train_hr / stem)
            Image.fromarray(rainy_rgb).save(train_lr / stem)
        else:
            Image.fromarray(clean_rgb).save(test_hr / stem)
            Image.fromarray(rainy_rgb).save(test_lr / stem)

    return root


__all__ = [
    "PROJECT_ROOT",
    "MSLKAD_ROOT",
    "PairedDerainingDataset",
    "build_dataloaders",
    "build_mslkad_model",
    "build_optimizer_and_scheduler",
    "ensure_smoke_dataset",
    "load_mslkad_checkpoint",
    "load_mslkad_config",
    "mslkad_forward_image",
    "mslkad_save_tensor",
    "save_mslkad_checkpoint",
    "set_global_seed",
]
