#!/usr/bin/env python3
"""Fault-tolerant CLI experiment orchestrator for ICIP 2026 MSLKAD loss ablations.

Features:
- Executes the ICIP 2026 MSLKAD baseline (`icip2026_baseline`) and proposed loss
  ablations (`loss_edge`, `loss_ssim`, `loss_lpips`, `loss_hybrid`) across
  configurable hyperparameter weights `lambda`.
- Checkpoint/Resume via `results/experiments.csv`: automatically skips any `exp_id`
  already recorded with `status == "completed"`, and flushes/fsyncs each row
  immediately upon completion or failure.
- Supports `--dry-run`, `--only-variant`, `--epochs`, `--subset-size`, and
  `--prepare-synthetic-dataset` for out-of-the-box validation on RTX 3090.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import traceback
from typing import Any, Dict, List, Optional, Sequence, Set

import torch

from src.mslkad_adapter import ensure_smoke_dataset, set_global_seed
from src.train_eval import ExperimentRunConfig, run_single_experiment

ICIP_TOPIC = "Image and Video Filtering, Processing, Restoration, and Enhancement"
ICIP_PAPER_REF = "Zeng_Xu_ICIP2026_MSLKAD"

CSV_COLUMNS: List[str] = [
    "exp_id",
    "status",
    "timestamp",
    "icip_topic",
    "icip_paper_ref",
    "variant_name",
    "loss_type",
    "lambda_weight",
    "epochs",
    "dataset",
    "num_eval_images",
    "psnr_db",
    "ssim",
    "lpips",
    "latency_ms_mean",
    "latency_ms_p95",
    "fps",
    "peak_vram_mb",
    "train_time_sec",
    "eval_time_sec",
]


def _format_lambda_tag(val: float) -> str:
    return f"{val:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def build_experiment_specs(
    lambdas: Sequence[float],
    epochs: int,
    dataset_name: str,
) -> List[Dict[str, Any]]:
    """Construct the ordered experiment matrix (Baseline + 4 loss families x lambdas)."""
    ds_slug = dataset_name.lower().replace("-", "_").replace(" ", "_")
    specs: List[Dict[str, Any]] = [
        {
            "exp_id": f"{ds_slug}_icip2026_baseline_e{epochs}",
            "variant_name": "icip2026_baseline",
            "loss_type": "baseline",
            "lambda_weight": 0.0,
        }
    ]

    ablation_families = ("loss_edge", "loss_ssim", "loss_lpips", "loss_hybrid")
    for loss_type in ablation_families:
        for lam in lambdas:
            lam_tag = _format_lambda_tag(lam)
            variant_name = f"{loss_type}_l{lam_tag}"
            specs.append(
                {
                    "exp_id": f"{ds_slug}_{variant_name}_e{epochs}",
                    "variant_name": variant_name,
                    "loss_type": loss_type,
                    "lambda_weight": float(lam),
                }
            )
    return specs


def load_completed_experiments(csv_path: Path) -> Set[str]:
    """Return set of `exp_id`s already marked `status == 'completed'` in `csv_path`."""
    if not csv_path.is_file():
        return set()
    completed: Set[str] = set()
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("status", "").strip().lower() == "completed":
                exp_id = row.get("exp_id", "").strip()
                if exp_id:
                    completed.add(exp_id)
    return completed


def append_and_flush_csv_row(csv_path: Path, row: Dict[str, Any]) -> None:
    """Append a single experiment record to `csv_path` and immediately flush + fsync."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.is_file() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        sanitized = {col: row.get(col, "") for col in CSV_COLUMNS}
        writer.writerow(sanitized)
        fh.flush()
        os.fsync(fh.fileno())


def filter_specs(specs: List[Dict[str, Any]], only_variant: Optional[str]) -> List[Dict[str, Any]]:
    """Filter experiment specs by comma-separated `variant_name`, `loss_type`, or `exp_id`."""
    if not only_variant:
        return specs
    tokens = {t.strip().lower() for t in only_variant.split(",") if t.strip()}
    matched = [
        s
        for s in specs
        if s["variant_name"].lower() in tokens
        or s["loss_type"].lower() in tokens
        or s["exp_id"].lower() in tokens
    ]
    if not matched:
        available = ", ".join(s["variant_name"] for s in specs)
        raise ValueError(f"--only-variant '{only_variant}' matched no experiments. Available: {available}")
    return matched


def resolve_data_root(args: argparse.Namespace) -> tuple[Path, str]:
    """Resolve dataset directory, auto-generating smoke/synthetic sets when requested."""
    if args.dry_run:
        smoke_dir = Path("datasets/synthetic_rain_smoke")
        ensure_smoke_dataset(
            smoke_dir,
            num_train=6,
            num_test=3,
            image_size=160,
            seed=args.seed,
        )
        return smoke_dir, "SyntheticRainSmoke"

    if args.prepare_synthetic_dataset:
        synth_dir = Path(args.data_root)
        ensure_smoke_dataset(
            synth_dir,
            num_train=max(64, args.subset_size or 120),
            num_test=max(20, args.eval_subset_size or 30),
            image_size=256,
            seed=args.seed,
        )
        return synth_dir, synth_dir.name

    explicit = Path(args.data_root).expanduser()
    if explicit.is_dir():
        return explicit, explicit.name

    for fallback in ("datasets/Rain200H", "datasets/Rain100H", "datasets/Rain200L", "datasets/Rain100L"):
        fb_path = Path(fallback)
        if fb_path.is_dir():
            return fb_path, fb_path.name

    raise FileNotFoundError(
        f"Dataset directory '{explicit}' was not found. Place paired LR/HR splits under "
        f"'{explicit}/{{train,test}}/{{LR,HR}}', pass `--data-root PATH`, or use "
        "`--prepare-synthetic-dataset` / `--dry-run`."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MSLKAD (IEEE ICIP 2026) baseline & perceptual/structural loss ablations."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="datasets/Rain200H",
        help="Root directory containing train/ and test/ paired splits (default: datasets/Rain200H).",
    )
    parser.add_argument(
        "--prepare-synthetic-dataset",
        action="store_true",
        help="If set, synthesize a paired rain-streak benchmark from natural images at --data-root.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Execute a fast 1-epoch end-to-end GPU smoke test across selected variants.",
    )
    parser.add_argument(
        "--only-variant",
        type=str,
        default=None,
        help="Comma-separated filter by variant_name, loss_type, or exp_id (e.g. 'icip2026_baseline,loss_lpips').",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Training epochs per experiment (default: 30, or 1 when --dry-run is active).",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="Deterministic cap on number of training pairs for fast RTX 3090 ablations.",
    )
    parser.add_argument(
        "--eval-subset-size",
        type=int,
        default=None,
        help="Optional deterministic cap on number of evaluation image pairs.",
    )
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[0.05, 0.10],
        help="Hyperparameter weights lambda tested for each proposed loss family (default: 0.05 0.10).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Per-step micro-batch size on single 24GB GPU (default: 2, matching 8/4 GPUs in MSLKAD).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4 -> effective batch_size=8).",
    )
    parser.add_argument("--patch-size", type=int, default=128, help="Training crop size (default: 128).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial AdamW learning rate (default: 1e-4).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes (default: 4).")
    parser.add_argument(
        "--pretrained-weights",
        type=str,
        default=None,
        help="Optional pretrained MSLKAD .pt checkpoint for fine-tuning.",
    )
    parser.add_argument(
        "--vgg-model-path",
        type=str,
        default=None,
        help="Optional path to local torchvision vgg19-dcbb9e9d.pth state_dict.",
    )
    parser.add_argument(
        "--no-lpips-in-hybrid",
        action="store_true",
        help="Exclude LPIPS from loss_hybrid (restricting hybrid to Sobel + MS-SSIM).",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed-precision (FP16) training on CUDA.",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Output CSV path (default: results/experiments.csv, or results/experiments_dry_run.csv on --dry-run).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run experiments even if already marked 'completed' in CSV.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    set_global_seed(args.seed, deterministic=True)

    epochs = args.epochs if args.epochs is not None else (1 if args.dry_run else 30)
    csv_path = Path(
        args.csv_path
        if args.csv_path is not None
        else ("results/experiments_dry_run.csv" if args.dry_run else "results/experiments.csv")
    )
    checkpoints_dir = Path("checkpoints/dry_run" if args.dry_run else "checkpoints")
    outputs_dir = Path("outputs/dry_run" if args.dry_run else "outputs")

    data_root, dataset_name = resolve_data_root(args)
    specs = build_experiment_specs(lambdas=args.lambdas, epochs=epochs, dataset_name=dataset_name)
    specs = filter_specs(specs, args.only_variant)

    completed_ids = set() if args.force else load_completed_experiments(csv_path)

    logging.info(
        "Orchestrating %d experiment(s) on dataset '%s' (%s) -> CSV: %s",
        len(specs),
        dataset_name,
        data_root,
        csv_path,
    )

    failures = 0
    for idx, spec in enumerate(specs, start=1):
        exp_id = spec["exp_id"]
        if exp_id in completed_ids:
            logging.info("[%d/%d] [SKIP] '%s' already completed in %s.", idx, len(specs), exp_id, csv_path)
            continue

        logging.info(
            "[%d/%d] [START] exp_id=%s | variant=%s | loss=%s | lambda=%.4f",
            idx,
            len(specs),
            exp_id,
            spec["variant_name"],
            spec["loss_type"],
            spec["lambda_weight"],
        )

        train_subset = args.subset_size
        eval_subset = args.eval_subset_size
        if args.dry_run:
            train_subset = train_subset or 4
            eval_subset = eval_subset or 2

        run_cfg = ExperimentRunConfig(
            exp_id=exp_id,
            variant_name=spec["variant_name"],
            loss_type=spec["loss_type"],
            lambda_weight=spec["lambda_weight"],
            data_root=data_root,
            dataset_name=dataset_name,
            epochs=epochs,
            batch_size=2 if args.dry_run else args.batch_size,
            grad_accum_steps=1 if args.dry_run else args.grad_accum_steps,
            patch_size=args.patch_size,
            lr=args.lr,
            num_workers=0 if args.dry_run else args.num_workers,
            train_subset_size=train_subset,
            eval_subset_size=eval_subset,
            pretrained_weights=args.pretrained_weights,
            vgg_model_path=args.vgg_model_path,
            use_vgg_loss=(not args.dry_run),
            include_lpips_in_hybrid=(not args.no_lpips_in_hybrid),
            latency_input_size=128 if args.dry_run else 256,
            latency_warmup=2 if args.dry_run else 10,
            latency_iters=5 if args.dry_run else 30,
            max_qualitative_panels=1 if args.dry_run else 4,
            tiny_debug_arch=args.dry_run,
            use_amp=args.amp,
            seed=args.seed,
            checkpoints_dir=checkpoints_dir,
            outputs_dir=outputs_dir,
            device=args.device,
        )

        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        base_row: Dict[str, Any] = {
            "exp_id": exp_id,
            "timestamp": now_iso,
            "icip_topic": ICIP_TOPIC,
            "icip_paper_ref": ICIP_PAPER_REF,
            "variant_name": spec["variant_name"],
            "loss_type": spec["loss_type"],
            "lambda_weight": spec["lambda_weight"],
            "epochs": epochs,
            "dataset": dataset_name,
        }

        try:
            metrics = run_single_experiment(run_cfg)
            row = {
                **base_row,
                "status": "completed",
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "num_eval_images": metrics["num_eval_images"],
                "psnr_db": round(metrics["psnr_db"], 4),
                "ssim": round(metrics["ssim"], 6),
                "lpips": round(metrics["lpips"], 6),
                "latency_ms_mean": round(metrics["latency_ms_mean"], 4),
                "latency_ms_p95": round(metrics["latency_ms_p95"], 4),
                "fps": round(metrics["fps"], 4),
                "peak_vram_mb": round(metrics["peak_vram_mb"], 2),
                "train_time_sec": round(metrics["train_time_sec"], 2),
                "eval_time_sec": round(metrics["eval_time_sec"], 2),
            }
            append_and_flush_csv_row(csv_path, row)
            completed_ids.add(exp_id)
            logging.info(
                "[%d/%d] [DONE] %s -> PSNR=%.3f dB | SSIM=%.4f | LPIPS=%.4f | Latency=%.2f ms | VRAM=%.1f MB",
                idx,
                len(specs),
                exp_id,
                metrics["psnr_db"],
                metrics["ssim"],
                metrics["lpips"],
                metrics["latency_ms_mean"],
                metrics["peak_vram_mb"],
            )
        except Exception as exc:
            failures += 1
            logging.error("[%d/%d] [FAIL] %s failed: %s\n%s", idx, len(specs), exp_id, exc, traceback.format_exc())
            fail_row = {
                **base_row,
                "status": "failed",
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            }
            append_and_flush_csv_row(csv_path, fail_row)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if failures > 0:
        logging.warning("Finished with %d failed experiment(s). Check %s.", failures, csv_path)
        return 1

    logging.info("All scheduled experiments completed successfully. Results saved to %s.", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
