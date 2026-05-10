# s4d/visualize_s4d_cls.py
import os, sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))  # /projects/.../S4D
FINETUNE_ROOT = os.path.join(REPO_ROOT, "finetune")
sys.path.insert(0, FINETUNE_ROOT)
sys.path.insert(0, REPO_ROOT)

# IMPORTANT: registers vitmoe_* into timm
import s4d.videomae  # noqa: F401  (must happen before create_model)

import argparse
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm


from timm.models import create_model
from datasets import build_dataset
from datasets.kinetics import VideoClsDatasetFrame
import torch.nn.functional as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--model", type=str, default="vitmoe_base_patch16_160")
    p.add_argument("--target_class", type=int, default=-1,
               help="class index to explain. -1 means explain predicted class")

    # build_dataset expects these sometimes
    p.add_argument("--test_num_segment", type=int, default=2)
    p.add_argument("--test_num_crop", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--reprob", type=float, default=0.0)
    p.add_argument("--aa", type=str, default="")
    p.add_argument("--train_interpolation", type=str, default="bicubic")
    p.add_argument("--augment", action="store_true", default=False)

    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--test_label_path", type=str, required=True)
    p.add_argument("--train_label_path", type=str, default="")
    p.add_argument("--video_id", type=str, default="",
               help="DFEW video id (e.g. 06316). Overrides --index if set.")

    p.add_argument("--data_set", type=str, default="DFEW")
    p.add_argument("--nb_classes", type=int, default=7)
    p.add_argument("--sfer_data_set", type=str, default="affectnet-7")

    p.add_argument("--input_size", type=int, default=160)
    p.add_argument("--short_side_size", type=int, default=160)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--display_frames", type=int, default=None, help="Number of frames to display in the figure while keeping model inference unchanged.")
    p.add_argument("--display_indices", type=str, default="", help="Comma-separated 1-based frame indices to display, e.g. 1,3,5,7,9,11,13,16")
    p.add_argument("--sampling_rate", type=int, default=4)
    p.add_argument("--tubelet_size", type=int, default=2)
    p.add_argument("--cmap", type=str, default="turbo", help="matplotlib colormap: jet/turbo/inferno")
    p.add_argument("--alpha", type=float, default=0.45, help="overlay alpha")
    p.add_argument("--pmin", type=float, default=5.0, help="lower percentile for clipping")
    p.add_argument("--pmax", type=float, default=95.0, help="upper percentile for clipping")
    p.add_argument("--gamma", type=float, default=0.7, help="gamma correction for heatmap contrast")


    # MoE args (match finetune configs)
    p.add_argument("--moe_type", type=str, default=None)
    p.add_argument(
        "--moe_layers",
        type=str,
        default="6",
        help="either int start (e.g. 6 -> [6..11]) or csv list (e.g. 8,9,10,11)",
    )
    p.add_argument("--num_experts", type=int, default=1)
    p.add_argument("--top_k", type=int, default=1)
    p.add_argument("--capacity_factor", type=float, default=1.0)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=16)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", type=str, default="attn_vis.png")
    p.add_argument("--panel_scale", type=float, default=4.0, help="Figure width/height scale per displayed frame")
    p.add_argument("--save_dpi", type=int, default=300, help="Saved figure DPI for Word/report use")
    p.add_argument("--title_fontsize", type=int, default=16)
    p.add_argument("--frame_label_fontsize", type=int, default=12)

    # which block to visualize attention from (default -1 = last block)
    p.add_argument("--block", type=int, default=-1)

    # Optional: if True, normalize heatmap globally across time (more comparable across rows)
    p.add_argument("--global_norm", action="store_true", default=False)

    return p.parse_args()


def parse_moe_layers(s: str):
    s = str(s).strip()
    if "," in s:
        return [int(x) for x in s.split(",") if x.strip() != ""]
    start = int(s)
    return list(range(start, 12))


def center_crop_square(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    left = (w - size) // 2
    top = (h - size) // 2
    return im.crop((left, top, left + size, top + size))

def to_colored_rgba(hm_up: np.ndarray, cmap_name: str, vmin: float, vmax: float):
    """
    hm_up: [H,W] float
    returns RGBA uint8 image [H,W,4]
    """
    hm = np.clip(hm_up, vmin, vmax)
    hm = (hm - vmin) / (vmax - vmin + 1e-8)
    rgba = plt.get_cmap(cmap_name)(hm) # float RGBA in [0,1]
    rgba = (rgba * 255).astype(np.uint8)
    return rgba

def upsample_bilinear(hm, out_size):
    # hm: [Hp,Wp] numpy
    t = torch.tensor(hm, dtype=torch.float32)[None, None, :, :]  # [1,1,Hp,Wp]
    t = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return t[0,0].numpy()



#@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- dataset (validation mode) ----
    dataset_val, _ = build_dataset(is_train=False, test_mode=False, args=args)
    if not isinstance(dataset_val, VideoClsDatasetFrame):
        raise RuntimeError(f"Expected VideoClsDatasetFrame, got {type(dataset_val)}")

    if args.video_id:
        # find index of the video in the dataset
        found = False
        for i in range(len(dataset_val)):
            _, _, s = dataset_val[i]
            if s == args.video_id:
                x, y, sample = dataset_val[i]
                found = True
                break
        if not found:
            raise RuntimeError(f"Video id {args.video_id} not found in test set")
    else:
        x, y, sample = dataset_val[args.index]

    x = x.unsqueeze(0).to(device)            # [1,C,T,H,W]

    pil_frames = dataset_val.load_video(sample)
    if len(pil_frames) == 0:
        raise RuntimeError(f"Failed to load frames for sample '{sample}'")

    # Match val pipeline: resize short_side_size x short_side_size then center crop input_size
    pil_proc = []
    for im in pil_frames:
        im = im.resize((args.short_side_size, args.short_side_size), resample=Image.BILINEAR)
        im = center_crop_square(im, args.input_size)
        pil_proc.append(im)

    # ---- model ----
    if args.sfer_data_set == "affectnet-7":
        sfer_nb = 7
    elif args.sfer_data_set == "affectnet-8":
        sfer_nb = 8
    else:
        sfer_nb = 7  # RAF-DB typical

    if "moe" in args.model:
        moe_layers = parse_moe_layers(args.moe_layers)
        model = create_model(
            args.model,
            pretrained=False,
            num_classes=args.nb_classes,
            multi_head=[sfer_nb, args.nb_classes],
            moe={
                "type": args.moe_type,
                "layers": moe_layers,
                "num_experts": args.num_experts,
                "top_k": args.top_k,
                "capacity_factor": args.capacity_factor,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
            },
        )
    else:
        model = create_model(
            args.model,
            pretrained=False,
            num_classes=args.nb_classes,
            multi_head=[sfer_nb, args.nb_classes],
        )

    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    # ---- forward ----
    logits = model(x)
    pred = int(torch.argmax(logits, dim=-1).item())

    # ---- Attention Rollout (S4D / VideoMAE tokens) ----
    # Note: many VideoMAE-style models have NO CLS token. We therefore compute a token-importance
    # map by rolling out attention across blocks, then averaging the resulting influence over query tokens.

    # Forward once to populate blk.attn.last_attn (stored in s4d.videomae.Attention)
    with torch.no_grad():
        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        elif isinstance(logits, dict):
            logits = logits.get("logits", list(logits.values())[0])

    pred = int(torch.argmax(logits, dim=-1).item())
    target = pred if args.target_class < 0 else int(args.target_class)

    # Collect attentions from all blocks (each: [B, heads, N, N])
    attn_list = []
    for i, blk in enumerate(model.blocks):
        # Some blocks may not have .attn (rare), guard it
        if not hasattr(blk, "attn"):
            continue
        a = getattr(blk.attn, "last_attn", None)
        if a is None:
            continue
        attn_list.append(a)

    if len(attn_list) == 0:
        raise RuntimeError("No attention maps found. Ensure s4d.videomae.Attention saves last_attn.")

    # If args.block is specified (>=0), use ONLY that block attention (no rollout across layers)
    if args.block >= 0:
        if args.block >= len(attn_list):
            raise RuntimeError(f"--block {args.block} out of range, only {len(attn_list)} attn blocks captured.")
        attn_stack = torch.stack([attn_list[args.block]])  # [1, B, H, N, N]
    else:
        attn_stack = torch.stack(attn_list)  # [L, B, H, N, N]

    # Average heads: [L, B, N, N]
    attn_mean = attn_stack.mean(dim=2)

    L, B, N, _ = attn_mean.shape
    eye = torch.eye(N, device=attn_mean.device)

    # Add residual + row-normalize
    attn_mean = attn_mean + eye
    attn_mean = attn_mean / attn_mean.sum(dim=-1, keepdim=True)

    # Rollout multiply across layers: [B, N, N]
    rollout = attn_mean[0]
    for i in range(1, L):
        rollout = attn_mean[i] @ rollout

    # No CLS token case: use mean over query tokens as "importance" per token
    # importance: [B, N]
    importance = rollout.mean(dim=1)

    # Drop any extra tokens if needed, and reshape into [T', Hp, Wp]
    Hp = args.input_size // 16
    Wp = args.input_size // 16
    Tprime = args.num_frames // args.tubelet_size
    expected = Tprime * Hp * Wp

    imp = importance[0]  # [N]

    # If there are extra tokens (rare), keep the last expected tokens
    if imp.numel() > expected:
        imp = imp[-expected:]
    elif imp.numel() < expected:
        raise RuntimeError(f"Token count mismatch: got {imp.numel()} expected {expected}")

    cam_map = imp.reshape(Tprime, Hp, Wp).detach().cpu().numpy()  # [T', Hp, Wp]

    print(f"[STATS] rollout cam: min={cam_map.min():.6e} max={cam_map.max():.6e} mean={cam_map.mean():.6e}")

    # ---- Normalize + Upsample ----
    # Match CLIP-S4D heatmap normalization:
    # 1) keep only positive evidence
    # 2) apply one global min-max normalization across all frames / tubelets
    # 3) apply gamma for contrast
    cam_map = np.maximum(cam_map, 0)

    gmin = cam_map.min()
    gmax = cam_map.max()
    den = (gmax - gmin) + 1e-8
    cam_norm = (cam_map - gmin) / den

    cam_norm = np.power(cam_norm, args.gamma)

    heatmaps = []
    for t in range(Tprime):
        hm_up = upsample_bilinear(cam_norm[t], args.input_size)
        heatmaps.append(hm_up)

    # ---- Plot (Attention Rollout) ----
    # Keep model inference at args.num_frames, but optionally display fewer evenly spaced frames.
    if args.display_indices.strip():
        raw_idx = [int(x.strip()) for x in args.display_indices.split(",") if x.strip()]
        display_idx = [i - 1 for i in raw_idx]
        bad = [i + 1 for i in display_idx if i < 0 or i >= args.num_frames]
        if bad:
            raise ValueError(f"display_indices out of range for num_frames={args.num_frames}: {bad}")
    elif args.display_frames is None or args.display_frames >= args.num_frames:
        display_idx = list(range(args.num_frames))
    else:
        display_idx = np.linspace(0, args.num_frames - 1, args.display_frames, dtype=int).tolist()

    nrows, ncols = 3, len(display_idx)
    plt.figure(figsize=(ncols * args.panel_scale, nrows * args.panel_scale))

    for col, f in enumerate(display_idx):
        raw = pil_proc[f]
        hm = heatmaps[f // args.tubelet_size]  # map frame -> tubelet heatmap

        # Row 1: Raw
        ax = plt.subplot(nrows, ncols, 0 * ncols + col + 1)
        ax.imshow(raw)
        ax.axis("off")
        ax.set_title(f"F{f+1}", fontsize=args.frame_label_fontsize)

        # Row 2: Image + Overlay
        ax = plt.subplot(nrows, ncols, 1 * ncols + col + 1)
        ax.imshow(raw)
        ax.imshow(hm, alpha=args.alpha, cmap=args.cmap)
        ax.axis("off")

        # Row 3: Overlay only
        ax = plt.subplot(nrows, ncols, 2 * ncols + col + 1)
        ax.imshow(hm, cmap=args.cmap)
        ax.axis("off")

   # plt.suptitle(
    #    "S4D - Attention Rollout (Mean-over-Query)\n"
    #    f"Predicted Emotion ID: {pred} | Target ID: {target} | Clip ID: {sample} | Model: {args.model} | Block: {args.block} | Gamma: {args.gamma}\n"
     #   "Row 1: Raw Frames | Row 2: Image + Overlay | Row 3: Overlay Only",
     #   fontsize=args.title_fontsize,
      #  y=0.98
    #)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(args.out, dpi=args.save_dpi, bbox_inches="tight")
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
