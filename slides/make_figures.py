"""Gera as figuras didáticas dos slides (métricas e termos de perda).

Para um par (imagem limpa, imagem com chuva) do Rain100H, produz em `slides/figures/`:

  A_imagens.png       imagem limpa x imagem com chuva
  B_psnr.png          erro ao quadrado por pixel no canal Y (base do PSNR)
  C_ssim.png          1 - SSIM local no canal Y (mesmo cálculo do protocolo)
  D_lpips.png         LPIPS espacial (AlexNet)
  E_mesmo_psnr.png    brilho, desfoque e ruído ajustados para o mesmo PSNR
  F0_l1.png           erro absoluto por pixel em RGB (termo L1 da perda do MSLKAD)
  F_laplaciano.png    1º nível da pirâmide Laplaciana (termo de borda do MSLKAD)
  G_vgg19.png         características da VGG19 (termo perceptual do MSLKAD)
  H_sobel.png         derivadas de Sobel horizontal e vertical (termo proposto)
  I_msssim.png        componentes do MS-SSIM nas 5 escalas (termo proposto)
  valores.json        valores numéricos usados nos títulos

Convenção de cores em todos os mapas: claro = mais diferença.

Todas as contas reutilizam `src/metrics.py` e `src/losses.py`, para que os valores
batam com os do artigo. Roda na CPU (não disputa a GPU).

Uso (a partir da raiz do repositório):
  python slides/make_figures.py --pair test-.../test/Rain100H --image 11.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.losses import (  # noqa: E402
    LaplacianEdgeLoss,
    SobelGradientLoss,
    StructuralSSIMLoss,
    VGGPerceptualLoss,
)
from src.metrics import (  # noqa: E402
    _get_mslkad_3d_gaussian_conv,
    _prepare_eval_pair_hwc255,
    compute_psnr_ssim,
)
from src.mslkad_adapter import mslkad_image_tensor, mslkad_read_rgb  # noqa: E402

CMAP = "magma"  # claro = mais diferença
DPI = 300

# Tamanho físico de cada figura (polegadas) = espaço que ela ocupa no slide.
# O slides.tex inclui cada figura com a MESMA largura, para escala 1:1 e fonte legível.
# Área útil do Beamer 16:9 (aspectratio=169): 5,51 x 3,49 in (398 x 252 pt).
FIGSIZE = {
    "A": (3.00, 2.70),   # coluna esquerda (0,55 da largura)
    "B": (5.20, 1.95),   # 2 itens abaixo
    "L1": (5.20, 1.85),  # 2-3 itens abaixo
    "C": (5.20, 1.85),   # 2 itens abaixo
    "D": (5.20, 1.55),   # 3 itens abaixo
    "E": (5.40, 2.00),   # 3 itens abaixo
    "F": (5.20, 1.55),   # 3 itens abaixo
    "G": (5.20, 1.40),   # 4 itens abaixo
    "H": (3.05, 2.85),   # coluna esquerda (0,56 da largura)
    "I": (5.40, 1.45),   # 4 itens abaixo
}


def _setup_style():
    """Usa a Latin Modern Roman (fonte serifada dos slides) em todas as figuras."""
    import subprocess
    from matplotlib import font_manager

    for name in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf"):
        try:
            path = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            path = ""
        if path:
            font_manager.fontManager.addfont(path)
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",       # grego e símbolos no estilo Computer Modern
        "axes.titlesize": 9,
        "axes.titlepad": 3,
        "font.size": 8,
    })


# ----------------------------------------------------------------------------
# Utilidades de desenho
# ----------------------------------------------------------------------------
def _rgb(t: torch.Tensor) -> np.ndarray:
    return t.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def _show(ax, img, title, cmap=None, vmin=None, vmax=None):
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    return im


def _colorbar(fig, ax, im):
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1)


def _fig(key, nrows, ncols):
    """Figura no tamanho exato do slide (sem recorte posterior)."""
    return plt.subplots(nrows, ncols, figsize=FIGSIZE[key], layout="constrained")


def _save(fig, out: Path):
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02, hspace=0.02)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"salvo: {out.relative_to(REPO)}")


def _fmt(x: float, nd: int) -> str:
    """Formata com vírgula decimal (padrão do artigo)."""
    return f"{x:.{nd}f}".replace(".", ",")


# ----------------------------------------------------------------------------
# Métricas (mesmo protocolo do artigo)
# ----------------------------------------------------------------------------
def y_pair(pred: torch.Tensor, target: torch.Tensor):
    """Canal Y (BT.601) em [0, 255], igual a `src/metrics.py`."""
    a, b = _prepare_eval_pair_hwc255(pred, target, crop_border=0, test_y_channel=True)
    return a[..., 0], b[..., 0]


def ssim_map_y(pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """Mapa SSIM local: mesma conta de `src/metrics.py::_ssim_3d_from_hwc255`."""
    img1, img2 = _prepare_eval_pair_hwc255(pred, target, crop_border=0, test_y_channel=True)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    conv3d = _get_mslkad_3d_gaussian_conv()
    t1 = torch.from_numpy(img1.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    t2 = torch.from_numpy(img2.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        mu1 = conv3d(t1).squeeze(0).squeeze(0)
        mu2 = conv3d(t2).squeeze(0).squeeze(0)
        s1 = conv3d(t1 * t1).squeeze(0).squeeze(0) - mu1 * mu1
        s2 = conv3d(t2 * t2).squeeze(0).squeeze(0) - mu2 * mu2
        s12 = conv3d(t1 * t2).squeeze(0).squeeze(0) - mu1 * mu2
        m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
    return m[..., 0].numpy()


class Lpips:
    def __init__(self):
        import lpips

        self.spatial = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval()

    @torch.no_grad()
    def map(self, pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
        a = 2 * pred.clamp(0, 1).unsqueeze(0) - 1
        b = 2 * target.clamp(0, 1).unsqueeze(0) - 1
        return self.spatial(a, b)[0, 0].numpy()


def metrics(pred, target, lp: Lpips):
    p, s = compute_psnr_ssim(pred.unsqueeze(0), target.unsqueeze(0), test_y_channel=True)
    return p, s, float(lp.map(pred, target).mean())


# ----------------------------------------------------------------------------
# MS-SSIM por escala (componentes usados pelo pytorch_msssim)
# ----------------------------------------------------------------------------
def _gauss_win(size=11, sigma=1.5):
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return (g / g.sum()).view(1, 1, 1, -1)


def _gfilter(x, win):
    c = x.shape[1]
    w = win.repeat(c, 1, 1, 1)
    x = F.conv2d(x, w, groups=c)
    return F.conv2d(x, w.transpose(2, 3), groups=c)


def msssim_scale_maps(pred, target, win_size=11):
    """Mapas por escala: 1-4 -> contraste x estrutura; 5 -> SSIM completo."""
    x, y = pred.clamp(0, 1).unsqueeze(0), target.clamp(0, 1).unsqueeze(0)
    win = _gauss_win(win_size)
    c1, c2 = 0.01**2, 0.03**2
    maps = []
    for j in range(5):
        mu1, mu2 = _gfilter(x, win), _gfilter(y, win)
        s1 = _gfilter(x * x, win) - mu1**2
        s2 = _gfilter(y * y, win) - mu2**2
        s12 = _gfilter(x * y, win) - mu1 * mu2
        cs = (2 * s12 + c2) / (s1 + s2 + c2)
        if j < 4:
            maps.append(("cs", cs.mean(1)[0].numpy(), tuple(x.shape[-2:])))
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
        else:
            ssim = ((2 * mu1 * mu2 + c1) / (mu1**2 + mu2**2 + c1)) * cs
            maps.append(("ssim", ssim.mean(1)[0].numpy(), tuple(x.shape[-2:])))
    return maps


# ----------------------------------------------------------------------------
# Distorções com o mesmo PSNR
# ----------------------------------------------------------------------------
def _bisect(fn, target_psnr, lo, hi, increasing_distortion=True, iters=40):
    """Acha o parâmetro que leva o PSNR(Y) ao valor alvo (PSNR cai com o parâmetro)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid) > target_psnr:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def same_psnr_variants(clean: torch.Tensor, target_psnr: float, seed: int = 0):
    def psnr_of(img):
        return compute_psnr_ssim(img.unsqueeze(0), clean.unsqueeze(0), test_y_channel=True)[0]

    def brightness(d):
        return (clean + d).clamp(0, 1)

    def blur(sigma):
        k = int(2 * round(3 * sigma) + 1)
        coords = torch.arange(k, dtype=torch.float32) - k // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g = (g / g.sum()).view(1, 1, 1, -1).repeat(3, 1, 1, 1)
        x = F.pad(clean.unsqueeze(0), (k // 2, k // 2, k // 2, k // 2), mode="replicate")
        x = F.conv2d(x, g, groups=3)
        x = F.conv2d(x, g.transpose(2, 3), groups=3)
        return x[0]

    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(clean.shape, generator=gen)

    def noisy(s):
        return (clean + s * noise).clamp(0, 1)

    d = _bisect(lambda v: psnr_of(brightness(v)), target_psnr, 0.0, 0.5)
    s = _bisect(lambda v: psnr_of(blur(v)), target_psnr, 0.3, 15.0)
    n = _bisect(lambda v: psnr_of(noisy(v)), target_psnr, 0.0, 0.5)
    return [
        ("Brilho deslocado", brightness(d), f"+{_fmt(d * 255, 1)} níveis"),
        ("Desfoque", blur(s), f"$\\sigma$ = {_fmt(s, 1)} px"),
        ("Ruído", noisy(n), f"$\\sigma$ = {_fmt(n * 255, 1)} níveis"),
    ]


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True, help="pasta com input/ e target/ (ex.: .../test/Rain100H)")
    ap.add_argument("--image", default="11.png", help="nome do arquivo (padrão: 11.png, o mesmo da Fig. 1)")
    ap.add_argument("--out", default=str(REPO / "slides" / "figures"))
    ap.add_argument("--same-psnr", type=float, default=25.0,
                    help="PSNR(Y) alvo do slide E, em dB (padrão: 25; precisa ser alcançável pelas três distorções)")
    args = ap.parse_args()

    root = Path(args.pair)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rainy = mslkad_image_tensor(mslkad_read_rgb(root / "input" / args.image))
    clean = mslkad_image_tensor(mslkad_read_rgb(root / "target" / args.image))
    torch.set_grad_enabled(False)
    _setup_style()
    lp = Lpips()
    vals = {"imagem": f"{root.name}/{args.image}"}

    # A -- imagens
    fig, axs = _fig("A", 1, 2)
    _show(axs[0], _rgb(clean), "Imagem limpa")
    _show(axs[1], _rgb(rainy), "Imagem com chuva")
    _save(fig, out / "A_imagens.png")

    # B -- PSNR
    yr, yc = y_pair(rainy, clean)
    err2 = (yr - yc) ** 2
    psnr, ssim, lpv = metrics(rainy, clean, lp)
    vals.update(psnr_db=psnr, ssim=ssim, lpips=lpv, mse_y=float(err2.mean()))
    fig, axs = _fig("B", 1, 3)
    _show(axs[0], yc, "Limpa (Y)", cmap="gray", vmin=0, vmax=255)
    _show(axs[1], yr, "Com chuva (Y)", cmap="gray", vmin=0, vmax=255)
    im = _show(axs[2], err2, f"Erro² por pixel\nPSNR = {_fmt(psnr, 2)} dB", cmap=CMAP,
               vmin=0, vmax=float(np.percentile(err2, 99)))
    _colorbar(fig, axs[2], im)
    _save(fig, out / "B_psnr.png")

    # C -- SSIM
    smap = ssim_map_y(rainy, clean)
    vals["ssim_map_mean"] = float(smap.mean())
    fig, axs = _fig("C", 1, 3)
    _show(axs[0], yc, "Limpa (Y)", cmap="gray", vmin=0, vmax=255)
    _show(axs[1], yr, "Com chuva (Y)", cmap="gray", vmin=0, vmax=255)
    im = _show(axs[2], 1 - smap, f"1 − SSIM local\nSSIM = {_fmt(ssim, 4)}", cmap=CMAP, vmin=0, vmax=1)
    _colorbar(fig, axs[2], im)
    _save(fig, out / "C_ssim.png")

    # D -- LPIPS
    lmap = lp.map(rainy, clean)
    fig, axs = _fig("D", 1, 3)
    _show(axs[0], _rgb(clean), "Limpa")
    _show(axs[1], _rgb(rainy), "Com chuva")
    im = _show(axs[2], lmap, f"LPIPS espacial\nLPIPS = {_fmt(lpv, 4)}", cmap=CMAP,
               vmin=0, vmax=float(np.percentile(lmap, 99)))
    _colorbar(fig, axs[2], im)
    _save(fig, out / "D_lpips.png")

    # E -- mesmo PSNR
    target_psnr = args.same_psnr
    variants = same_psnr_variants(clean, target_psnr)
    fig, axs = _fig("E", 1, 4)
    _show(axs[0], _rgb(clean), "Limpa\n(referência)\n \n ")
    vals["mesmo_psnr"] = []
    for ax, (name, img, param) in zip(axs[1:], variants):
        p, s, l = metrics(img, clean, lp)
        vals["mesmo_psnr"].append(dict(distorcao=name, parametro=param, psnr_db=p, ssim=s, lpips=l))
        _show(ax, _rgb(img), f"{name}\n{param}\nSSIM {_fmt(s, 3)}\nLPIPS {_fmt(l, 3)}")
    fig.suptitle(f"PSNR(Y) = {_fmt(vals['mesmo_psnr'][0]['psnr_db'], 2)} dB nas três distorções", fontsize=9)
    _save(fig, out / "E_mesmo_psnr.png")

    # F0 -- L1 (termo de pixel do MSLKAD): erro absoluto médio nos canais RGB
    absdiff = (rainy - clean).abs()
    l1 = float(absdiff.mean())
    vals["L_L1"] = l1
    amap = absdiff.mean(0).numpy()
    fig, axs = _fig("L1", 1, 3)
    _show(axs[0], _rgb(clean), "Limpa")
    _show(axs[1], _rgb(rainy), "Com chuva")
    im = _show(axs[2], amap, f"|Diferença| por pixel (RGB)\nmédia = {_fmt(l1, 4)}", cmap=CMAP,
               vmin=0, vmax=float(np.percentile(amap, 99)))
    _colorbar(fig, axs[2], im)
    _save(fig, out / "F0_l1.png")

    # F -- Laplaciano (termo de borda do MSLKAD)
    lap = LaplacianEdgeLoss()
    lc, lr = lap.laplacian_kernel(clean.unsqueeze(0))[0], lap.laplacian_kernel(rainy.unsqueeze(0))[0]
    vals["L_EDGE_charbonnier"] = float(lap(rainy.unsqueeze(0), clean.unsqueeze(0)))
    show_c, show_r = lc.abs().mean(0).numpy(), lr.abs().mean(0).numpy()
    diff = (lr - lc).abs().mean(0).numpy()
    vmax = float(np.percentile(np.concatenate([show_c.ravel(), show_r.ravel()]), 99))
    fig, axs = _fig("F", 1, 3)
    _show(axs[0], show_c, "Laplaciano da limpa", cmap="gray", vmin=0, vmax=vmax)
    _show(axs[1], show_r, "Laplaciano com chuva", cmap="gray", vmin=0, vmax=vmax)
    im = _show(axs[2], diff, "|Diferença| (penalizada)", cmap=CMAP, vmin=0,
               vmax=float(np.percentile(diff, 99)))
    _colorbar(fig, axs[2], im)
    _save(fig, out / "F_laplaciano.png")

    # G -- VGG19 (termo perceptual do MSLKAD)
    vgg = VGGPerceptualLoss(allow_auto_download=True)
    fc = vgg._extract_features(clean.unsqueeze(0))
    fr = vgg._extract_features(rainy.unsqueeze(0))
    vals["L_PL_mse"] = float(vgg(rainy.unsqueeze(0), clean.unsqueeze(0)))
    k = len(fc) - 1  # camada mais profunda usada (relu3_1, 1/4 da resolução)
    ec, er = fc[k][0].abs().mean(0).numpy(), fr[k][0].abs().mean(0).numpy()
    dv = ((fr[k] - fc[k]) ** 2).mean(1)[0].numpy()
    vmax = float(np.percentile(np.concatenate([ec.ravel(), er.ravel()]), 99))
    fig, axs = _fig("G", 1, 3)
    _show(axs[0], ec, "VGG19: limpa", cmap="gray", vmin=0, vmax=vmax)
    _show(axs[1], er, "VGG19: com chuva", cmap="gray", vmin=0, vmax=vmax)
    im = _show(axs[2], dv, "Diferença²", cmap=CMAP, vmin=0,
               vmax=float(np.percentile(dv, 99)))
    _colorbar(fig, axs[2], im)
    _save(fig, out / "G_vgg19.png")

    # H -- Sobel (termo proposto)
    sob = SobelGradientLoss()
    gxc, gyc = (g[0] for g in sob.compute_gradients(clean.unsqueeze(0)))
    gxr, gyr = (g[0] for g in sob.compute_gradients(rainy.unsqueeze(0)))
    lx = float((gxr - gxc).abs().mean())
    ly = float((gyr - gyc).abs().mean())
    vals.update(L_sobel_x=lx, L_sobel_y=ly, L_sobel=lx + ly)
    imgs = [gxc, gxr, gyc, gyr]
    vmax = float(np.percentile(np.concatenate([g.abs().mean(0).numpy().ravel() for g in imgs]), 99))
    dx, dy = (gxr - gxc).abs().mean(0).numpy(), (gyr - gyc).abs().mean(0).numpy()
    dmax = float(np.percentile(np.concatenate([dx.ravel(), dy.ravel()]), 99))
    fig, axs = _fig("H", 2, 3)
    _show(axs[0, 0], gxc.abs().mean(0).numpy(), r"$|\nabla_x|$ limpa", cmap="gray", vmin=0, vmax=vmax)
    _show(axs[0, 1], gxr.abs().mean(0).numpy(), r"$|\nabla_x|$ com chuva", cmap="gray", vmin=0, vmax=vmax)
    im = _show(axs[0, 2], dx, f"Dif. em $x$: {_fmt(lx, 3)}", cmap=CMAP, vmin=0, vmax=dmax)
    _colorbar(fig, axs[0, 2], im)
    _show(axs[1, 0], gyc.abs().mean(0).numpy(), r"$|\nabla_y|$ limpa", cmap="gray", vmin=0, vmax=vmax)
    _show(axs[1, 1], gyr.abs().mean(0).numpy(), r"$|\nabla_y|$ com chuva", cmap="gray", vmin=0, vmax=vmax)
    im = _show(axs[1, 2], dy, f"Dif. em $y$: {_fmt(ly, 3)}", cmap=CMAP, vmin=0, vmax=dmax)
    _colorbar(fig, axs[1, 2], im)
    _save(fig, out / "H_sobel.png")

    # I -- MS-SSIM (termo proposto)
    loss_ms = float(StructuralSSIMLoss(mode="ms_ssim")(rainy.unsqueeze(0), clean.unsqueeze(0)))
    vals.update(ms_ssim=1 - loss_ms, L_ms_ssim=loss_ms)
    maps = msssim_scale_maps(rainy, clean)
    vals["msssim_escalas"] = [dict(escala=j + 1, tipo=t, h=hw[0], w=hw[1], media=float(m.mean()))
                              for j, (t, m, hw) in enumerate(maps)]
    fig, axs = _fig("I", 1, 5)
    for j, (ax, (t, m, hw)) in enumerate(zip(axs, maps)):
        im = _show(ax, 1 - m, f"Escala {j + 1}\n{hw[1]}×{hw[0]}", cmap=CMAP, vmin=0, vmax=1)
    _colorbar(fig, axs[-1], im)
    fig.suptitle("Claro = menos semelhante.  Escalas 1–4: 1 − contraste·estrutura.  Escala 5: 1 − SSIM completo.",
                 fontsize=8)
    _save(fig, out / "I_msssim.png")

    (out / "valores.json").write_text(json.dumps(vals, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(vals, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
