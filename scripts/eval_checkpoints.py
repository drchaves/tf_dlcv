"""Reavalia checkpoints MSLKAD no conjunto de teste (PSNR/SSIM no canal Y; LPIPS opcional).

Uso (a partir da raiz do repositório):
  python -I scripts/eval_checkpoints.py . TEST_SPLIT CKPT [CKPT ...] [--lpips] > results/arquivo.tsv

Replica a avaliação de src/train_eval.py::evaluate_model (imagem inteira, sem tiles,
canal Y BT.601, sem recorte de bordas), sem treinar nada.
"""
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
use_lpips = "--lpips" in sys.argv
repo, test_split, ckpts = Path(args[0]).resolve(), Path(args[1]).resolve(), args[2:]
sys.path.insert(0, str(repo))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.mslkad_adapter import (  # noqa: E402
    PairedDerainingDataset,
    build_mslkad_model,
    load_mslkad_checkpoint,
    load_mslkad_config,
    mslkad_forward_image,
)
from src.metrics import compute_psnr_ssim  # noqa: E402

device = torch.device("cuda")
ds = PairedDerainingDataset(test_split, is_train=False)
loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
print(f"# pares de teste: {len(ds)}", flush=True)

lpips_fn = None
if use_lpips:
    import lpips

    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

cfg = load_mslkad_config()
model, cfg = build_mslkad_model(cfg, device=device)
model.eval()

print("ckpt\tepoch\tpsnr_y\tssim_y\tlpips", flush=True)
for ck in ckpts:
    meta = load_mslkad_checkpoint(model, ck)
    model.eval()
    ps, ss, lp = [], [], []
    with torch.inference_mode():
        for rainy, clean, _ in loader:
            rainy = rainy.to(device, dtype=torch.float32)
            clean = clean.to(device, dtype=torch.float32)
            out = mslkad_forward_image(model, rainy, tile_size=0, tile_overlap=32)
            p, s = compute_psnr_ssim(out, clean, crop_border=0, test_y_channel=True)
            ps.append(p)
            ss.append(s)
            if lpips_fn is not None:
                a = torch.clamp(out, 0, 1) * 2 - 1
                b = torch.clamp(clean, 0, 1) * 2 - 1
                lp.append(float(lpips_fn(a, b).mean()))
    n = len(ps)
    lp_mean = f"{sum(lp) / n:.4f}" if lp else "-"
    print(f"{Path(ck).name}\t{meta.get('epoch')}\t{sum(ps) / n:.4f}\t{sum(ss) / n:.6f}\t{lp_mean}", flush=True)
