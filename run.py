#!/usr/bin/env python3
# run_panel.py — Inference + comparison panel with ROI zooms and progress/GPU stats

from __future__ import annotations
import argparse, os, sys, subprocess
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tqdm import tqdm


# ---------------- Repo import helpers ----------------
def add_repo_to_syspath(root: str):
    for p in (root, os.path.join(root, "project"), os.path.join(root, "project", "models")):
        if p not in sys.path:
            sys.path.append(p)

add_repo_to_syspath(os.getcwd())


# ---- load models (no-mlflow) ----
def resolve_model_pth(dir_or_pth: str) -> str:
    if dir_or_pth.endswith(".pth"):
        if not os.path.exists(dir_or_pth):
            raise FileNotFoundError(dir_or_pth)
        return dir_or_pth
    p = os.path.join(dir_or_pth, "data", "model.pth")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Expected {p}")
    return p

def load_model_no_mlflow(dir_or_pth: str, device: torch.device) -> torch.nn.Module:
    model_pth = resolve_model_pth(dir_or_pth)
    # TorchScript?
    try:
        m = torch.jit.load(model_pth, map_location=device)
        return m.eval().to(device)
    except Exception:
        pass
    # Raw pickle
    obj = torch.load(model_pth, map_location=device, weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return obj.eval().to(device)
    raise RuntimeError(f"{model_pth} is not a torch.nn.Module")


# ---------------- I/O & utils ----------------
def load_nii_3d(path: str) -> tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(path)
    arr = np.asarray(img.get_fdata(dtype=np.float32))
    arr = np.squeeze(arr)
    if arr.ndim != 3: raise ValueError(f"Expected 3D NIfTI, got {arr.shape}")
    p1, p99 = np.percentile(arr, [1, 99])
    if p99 > p1:
        arr = np.clip((arr - p1) / (p99 - p1), 0.0, 1.0)
    else:
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    # [X,Y,Z] -> [D,H,W]
    arr = np.moveaxis(arr, (0,1,2), (2,1,0))
    return arr, img

def to_t5(x: np.ndarray, dev: torch.device) -> torch.Tensor:
    return torch.from_numpy(x.astype(np.float32))[None,None].to(dev)

def to_np3d(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().squeeze(0).squeeze(0).numpy()

def resize_to(x5: torch.Tensor, size: Tuple[int,int,int]) -> torch.Tensor:
    return F.interpolate(x5, size=size, mode="trilinear", align_corners=False)

def fmt_gb(b: int|float) -> str:
    return f"{(float(b) / (1024**3)):.2f} GB"

def gpu_mem_stats(device: torch.device) -> dict:
    """Return dict with used/total via mem_get_info + allocated/reserved."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {}
    idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        free, total = torch.cuda.mem_get_info(idx)    # bytes
        used = total - free
    except Exception:
        # Fallback if mem_get_info not available
        total = torch.cuda.get_device_properties(idx).total_memory
        used = torch.cuda.memory_reserved(idx)
    alloc = torch.cuda.memory_allocated(idx)
    reserv = torch.cuda.memory_reserved(idx)
    return dict(used=used, total=total, alloc=alloc, reserved=reserv)

def print_device_banner(dev: torch.device):
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        m = gpu_mem_stats(dev)
        print(f"[device] CUDA:{idx} — {name}")
        if m:
            print(f"[device] GPU mem used: {fmt_gb(m['used'])} / {fmt_gb(m['total'])} "
                  f"(alloc: {fmt_gb(m['alloc'])}, reserved: {fmt_gb(m['reserved'])})")
    else:
        print("[device] CPU")

# (optional) instantaneous utilization via nvidia-smi (best-effort; may fail silently)
def nvidia_smi_util(idx: int) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             f"--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits",
             f"-i={idx}"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.2,
        ).strip()
        if out:
            util, mused, mtotal = [x.strip() for x in out.split(",")]
            return f"util:{util}% mem:{mused}/{mtotal} MiB"
    except Exception:
        pass
    return None


# ---------------- Conditioning ----------------
def make_conditioning(dev: torch.device, latent_shape, gender, age, vent, brain):
    AGE_MIN, AGE_MAX = 44.0, 82.0
    age_norm = float(np.clip((age-AGE_MIN)/(AGE_MAX-AGE_MIN), 0.0, 1.0))
    vec = torch.tensor([[gender, age_norm, vent, brain]], dtype=torch.float32, device=dev)  # [1,4]
    _,_,D,H,W = latent_shape
    c_concat = vec.view(1,4,1,1,1).expand(1,4,D,H,W)  # [1,4,D,H,W]
    c_cross  = vec.unsqueeze(1)                        # [1,1,4]
    return {"c_concat":[c_concat], "c_crossattn":[c_cross]}


# ---------------- DDPM + VAE with progress ----------------
def ddpm_sample_and_decode(ddpm_dir: str, vae_dir: str, dev: torch.device,
                           steps: int, latent_shape=(1,3,20,28,20),
                           cond: Optional[Dict[str,List[torch.Tensor]]] = None,
                           show_progress: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    ddpm = load_model_no_mlflow(ddpm_dir, dev)
    vae  = load_model_no_mlflow(vae_dir,  dev)

    with torch.no_grad():
        z = torch.randn(latent_shape, device=dev)
        T = getattr(ddpm, "num_timesteps", steps)
        nsteps = min(int(T), int(steps))

        if show_progress:
            print("[stage] DDPM sampling…")
            idx = dev.index if dev.index is not None else (torch.cuda.current_device() if dev.type=="cuda" else 0)
            pbar = tqdm(range(nsteps-1, -1, -1), total=nsteps, ncols=100, leave=True)
        else:
            pbar = range(nsteps-1, -1, -1)

        for i in pbar:
            t = torch.full((1,), i, device=dev, dtype=torch.long)
            z = ddpm.p_sample(z, cond if cond else {}, t, clip_denoised=getattr(ddpm, "clip_denoised", False))

            if show_progress and dev.type == "cuda":
                m = gpu_mem_stats(dev)
                postfix = {
                    "used": f"{fmt_gb(m['used'])}/{fmt_gb(m['total'])}",
                    "alloc": fmt_gb(m['alloc']),
                    "res": fmt_gb(m['reserved']),
                }
                # also try nvidia-smi util (best-effort)
                util = nvidia_smi_util(idx)
                if util: postfix["smi"] = util
                try:
                    pbar.set_postfix(postfix)
                except Exception:
                    pass

        if show_progress:
            print("[stage] VAE decode…")
        # Decode
        if hasattr(vae, "reconstruct_ldm_outputs"):
            sr_ldm = vae.reconstruct_ldm_outputs(z)
        elif hasattr(vae, "decode"):
            sr_ldm = vae.decode(z)
        else:
            raise RuntimeError("Decoder has neither reconstruct_ldm_outputs(z) nor decode(z).")
        sr_ldm = torch.clamp(sr_ldm, 0.0, 1.0)
        return z, sr_ldm


# ---------------- Panel helpers ----------------
def get_slice(vol: np.ndarray, plane: str, idx: Optional[int]=None) -> np.ndarray:
    D,H,W = vol.shape
    if plane=="coronal":
        if idx is None: idx = W//2
        sl = vol[:,:,idx]  # [D,H]
        sl = np.transpose(sl)  # -> [H,D]
    elif plane=="sagittal":
        if idx is None: idx = H//2
        sl = vol[:,idx,:]  # [D,W]
        sl = np.transpose(sl)  # -> [W,D]
    elif plane=="axial":
        if idx is None: idx = D//2
        sl = vol[idx,:,:]  # [H,W]
    else:
        raise ValueError("plane must be axial|sagittal|coronal")
    return sl

def draw_panel(row_specs: List[dict], titles: List[str], roi_rel=(0.4,0.45,0.18,0.18),
               save_path: Path=None, dpi=200, cmap="gray"):
    n_rows = len(row_specs)
    n_cols = len(titles)
    assert all(len(r["images"])==n_cols for r in row_specs)

    fig_h = 3.2*n_rows*2
    fig, axs = plt.subplots(n_rows*2, n_cols, figsize=(12.0, fig_h))
    if n_rows==1: axs = np.atleast_2d(axs)

    PINK = (1.0, 0.7, 0.8)

    for r, row in enumerate(row_specs):
        imgs = row["images"]
        for c, img in enumerate(imgs):
            ax_main = axs[r*2, c]
            ax_zoom = axs[r*2+1, c]

            ax_main.imshow(img, cmap=cmap)
            ax_main.set_xticks([]); ax_main.set_yticks([])
            if r==0:
                ax_main.set_title(titles[c], fontsize=11, pad=6)

            H,W = img.shape
            x_rel,y_rel,w_rel,h_rel = roi_rel
            x = int(round(W*x_rel)); y = int(round(H*y_rel))
            w = max(4,int(round(W*w_rel))); h = max(4,int(round(H*h_rel)))
            rect = Rectangle((x, y), w, h, fill=False, ec=PINK, lw=2)
            ax_main.add_patch(rect)

            crop = img[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]
            ax_zoom.imshow(crop, cmap=cmap)
            ax_zoom.set_xticks([]); ax_zoom.set_yticks([])
            for spine in ax_zoom.spines.values():
                spine.set_edgecolor(PINK); spine.set_linewidth(2)

        axs[r*2,0].set_ylabel(row.get("row_title",""), rotation=90, labelpad=18, fontsize=11, va="center")

    plt.tight_layout(h_pad=0.8, w_pad=0.5)
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved panel: {save_path}")
    plt.close(fig)


# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser("Comparison panel with ROI zooms and terminal progress/GPU stats")
    ap.add_argument("--input", required=True, type=str, help="under-res NIfTI")
    ap.add_argument("--input2", type=str, default=None, help="optional second LR for 2nd row")
    ap.add_argument("--ddpm_pth", default="./model/ddpm", type=str)
    ap.add_argument("--vae_pth",  default="./model/vae",  type=str)
    ap.add_argument("--device",   default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--steps",    default=200, type=int)
    ap.add_argument("--save_dir", default="./outputs", type=str)
    ap.add_argument("--plane",    default="coronal", choices=["axial","sagittal","coronal"])
    ap.add_argument("--slice_idx", type=int, default=-1, help="-1 for mid-slice")
    ap.add_argument("--roi_rel",  nargs=4, type=float, default=[0.43,0.58,0.18,0.18],
                    help="relative ROI (x y w h) in 0..1")
    ap.add_argument("--hr", type=str, default=None, help="path to HR NIfTI (for True column)")
    ap.add_argument("--decoder_sr_nii", type=str, default=None, help="optional precomputed decoder-only SR")
    ap.add_argument("--unires_nii", type=str, default=None, help="optional UniRes SR")
    ap.add_argument("--gender", type=float, default=1.0)
    ap.add_argument("--age",    type=float, default=60.0)
    ap.add_argument("--vent",   type=float, default=0.4)
    ap.add_argument("--brain",  type=float, default=0.6)
    ap.add_argument("--no_progress", action="store_true", help="disable progress/GPU bar")
    args = ap.parse_args()

    dev = torch.device(args.device if (args.device=="cuda" and torch.cuda.is_available()) else "cpu")
    print_device_banner(dev)
    out_dir = Path(args.save_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # ---- row 1
    lr1_np, _ = load_nii_3d(args.input)
    lr1_t5 = to_t5(lr1_np, dev)
    latent_shape = (1,3,20,28,20)
    cond = make_conditioning(dev, latent_shape, args.gender, args.age, args.vent, args.brain)
    z1, sr1_t5 = ddpm_sample_and_decode(
        args.ddpm_pth, args.vae_pth, dev, args.steps, latent_shape, cond,
        show_progress=(not args.no_progress)
    )
    sr1_np = to_np3d(sr1_t5)
    cubic1_np = to_np3d(resize_to(lr1_t5, sr1_t5.shape[-3:]))

    dec1_np = None
    if args.decoder_sr_nii and os.path.exists(args.decoder_sr_nii):
        dec1_np, _ = load_nii_3d(args.decoder_sr_nii)

    unires1_np = None
    if args.unires_nii and os.path.exists(args.unires_nii):
        unires1_np, _ = load_nii_3d(args.unires_nii)

    true1_np = None
    if args.hr and os.path.exists(args.hr):
        true1_np, _ = load_nii_3d(args.hr)

    def pick_idx(vol: np.ndarray, plane: str, idx: int):
        if idx>=0: return idx
        D,H,W = vol.shape
        return {"axial":D//2, "sagittal":H//2, "coronal":W//2}[plane]

    idx1 = pick_idx(sr1_np, args.plane, args.slice_idx)

    cols = [("Input", get_slice(lr1_np, args.plane, pick_idx(lr1_np, args.plane, idx1))),
            ("InverseSR(LDM)", get_slice(sr1_np, args.plane, idx1)),
            ("Cubic", get_slice(cubic1_np, args.plane, pick_idx(cubic1_np, args.plane, idx1)))]

    if dec1_np is not None:
        cols.append(("InverseSR(Decoder)", get_slice(dec1_np, args.plane, pick_idx(dec1_np, args.plane, idx1))))
    if unires1_np is not None:
        cols.append(("UniRes", get_slice(unires1_np, args.plane, pick_idx(unires1_np, args.plane, idx1))))
    if true1_np is not None:
        cols.append(("True", get_slice(true1_np, args.plane, pick_idx(true1_np, args.plane, idx1))))

    titles = [c[0] for c in cols]
    row1_imgs = [c[1] for c in cols]
    rows = [{"row_title":"", "images":row1_imgs}]

    # ---- row 2 (optional)
    if args.input2:
        lr2_np, _ = load_nii_3d(args.input2)
        lr2_t5 = to_t5(lr2_np, dev)
        # reuse the same SR model for row2 (new sample)
        _, sr2_t5 = ddpm_sample_and_decode(
            args.ddpm_pth, args.vae_pth, dev, args.steps, latent_shape, cond,
            show_progress=(not args.no_progress)
        )
        sr2_np = to_np3d(sr2_t5)
        cubic2_np = to_np3d(resize_to(lr2_t5, sr2_t5.shape[-3:]))

        idx2 = pick_idx(sr2_np, args.plane, -1)
        row2 = [get_slice(lr2_np, args.plane, pick_idx(lr2_np, args.plane, idx2)),
                get_slice(sr2_np, args.plane, idx2),
                get_slice(cubic2_np, args.plane, pick_idx(cubic2_np, args.plane, idx2))]
        if dec1_np is not None:
            row2.append(get_slice(dec1_np, args.plane, pick_idx(dec1_np, args.plane, idx2)))
        if unires1_np is not None:
            row2.append(get_slice(unires1_np, args.plane, pick_idx(unires1_np, args.plane, idx2)))
        if true1_np is not None:
            row2.append(get_slice(true1_np, args.plane, pick_idx(true1_np, args.plane, idx2)))

        rows.append({"row_title":"", "images":row2})

    save_path = Path(args.save_dir) / "panel_compare.png"
    draw_panel(rows, titles, roi_rel=tuple(args.roi_rel), save_path=save_path, dpi=220)

if __name__ == "__main__":
    main()
