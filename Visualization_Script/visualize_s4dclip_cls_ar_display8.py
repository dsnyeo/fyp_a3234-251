import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import types
import time
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x

from transformers import CLIPVisionModel, CLIPImageProcessor

def _import_moae_class():
    """
    Tries a few common import paths used in S4D/S4D++ repos.
    If none exist, falls back to a tiny MLP adapter so the script still runs.
    """
    candidates = [
        ("finetune.s4d.videomae", "SparseMoAE"),
    ]
    for mod, name in candidates:
        try:
            m = __import__(mod, fromlist=[name])
            return getattr(m, name)
        except Exception:
            pass

def _inject_moae_into_clip(clip: CLIPVisionModel, args):
    """
    Attach MoAE adapter(s) to each CLIP transformer block and monkey-patch block forward to:
      residual + ffn_out + moae_out
    This mirrors the PDF guidance you attached.

    Notes:
    - We only inject if args.moe_type is not None and args.num_experts > 0.
    - MoAE layers selection uses args.moe_layers (list of layer indices).
    """
    if args.moe_type is None or args.num_experts <= 0:
        return
    SparseMoAE = _import_moae_class()
    if SparseMoAE is None:
        raise ImportError(
            "Could not import SparseMoAE. "
            "Update _import_moae_class() with the correct module path from your training repo."
    )

    # Ensure args.moe_layers is a list of indices
    if isinstance(args.moe_layers, int):
        moe_layers = list(range(args.moe_layers, clip.config.num_hidden_layers))
    else:
        moe_layers = list(args.moe_layers)

    hidden = clip.config.hidden_size
    adapter_dim = getattr(args, "adapter_dim", 64)

    for layer_idx, layer in enumerate(clip.vision_model.encoder.layers):
        if layer_idx not in moe_layers:
            continue

        layer.moae = SparseMoAE(
            in_features=hidden,
            hidden_features=args.adapter_dim,
            out_features=None,
            act_layer=nn.GELU,          # ✅ important
            drop=0.0,                   # optional
            num_experts=args.num_experts,
            top_k=args.top_k,
            capacity_factor=args.capacity_factor,
            mlp_ratio=0.25,             # optional: can tune
            skip_connect=True,          # optional
        )

        # Monkey-patch forward to add adapter output in FFN path
        def forward_with_moae(
            self,
            hidden_states,
            attention_mask=None,
            causal_attention_mask=None,
            output_attentions=False,
        ):
            # Self-attention (pre-norm)
            residual = hidden_states
            hidden_states = self.layer_norm1(hidden_states)
            attn_out = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                causal_attention_mask=causal_attention_mask,
                output_attentions=output_attentions,
            )
            if output_attentions:
                hidden_states, attn_weights = attn_out
            else:
                hidden_states = attn_out[0]
                attn_weights = None
            hidden_states = residual + hidden_states

            # Feed-forward + adapter (pre-norm)
            residual = hidden_states
            hidden_states = self.layer_norm2(hidden_states)
            ffn_out = self.mlp(hidden_states)
            # --- FP32 MoE routing/adaptation to prevent AMP overflow ---
            with torch.cuda.amp.autocast(enabled=False):
                adapt_out = self.moae(hidden_states.float())
                # Optional: if moae returns fp32 and you want to keep the rest fp16/bf16
                adapt_out = adapt_out.to(hidden_states.dtype)
            hidden_states = residual + ffn_out + adapt_out

            if output_attentions:
                return hidden_states, attn_weights
            return (hidden_states,)

        layer.forward = types.MethodType(forward_with_moae, layer)

# --- Match YOUR DFEW label index order (from your screenshot) ---
EMO_LABELS_7 = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]


# ----------------------------
# Minimal copy of your modules
# (kept small + compatible)
# ----------------------------
class TemporalAttnPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, feats):
        if feats.dim() == 2:
            feats = feats.unsqueeze(1)
        attn_logits = self.score(feats).squeeze(-1)  # [B,T]
        attn = torch.softmax(attn_logits, dim=1)
        pooled = (feats * attn.unsqueeze(-1)).sum(dim=1)
        return pooled, attn


class SeqSharedGate(nn.Module):
    def __init__(self, dim: int, hidden_ratio: float = 0.25):
        super().__init__()
        hidden = max(1, int(dim * hidden_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, feats):
        x_bar = feats.mean(dim=1)          # [B,D]
        m = torch.sigmoid(self.mlp(x_bar)) # [B,D]
        feats = feats * m.unsqueeze(1)
        return feats, m


class FrameGate(nn.Module):
    def __init__(self, dim: int, hidden_ratio: float = 0.25):
        super().__init__()
        hidden = max(1, int(dim * hidden_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, feats):
        m = torch.sigmoid(self.mlp(feats))  # [B,T,D]
        feats = feats * m
        return feats, m


class S4DClipModel(nn.Module):
    """
    Matches your run_class_finetuning forward for video:
      x: [B,T,3,H,W] or [B,3,T,H,W]
      clip(pixel_values=[B*T,3,H,W]) -> pooler_output -> [B,T,D]
      optional gates -> temporal_pool -> fc_dynamic -> logits
    """
    def __init__(
        self,
        clip_backbone: CLIPVisionModel,
        num_classes_dfer: int = 7,
        temporal_pool: str = "mean",
        gate_type: str = "none",
        gate_hidden_ratio: float = 0.25,
    ):
        super().__init__()
        self.clip = clip_backbone
        hidden = clip_backbone.config.hidden_size

        self.temporal_pool = temporal_pool
        self.attn_pool = TemporalAttnPool(hidden) if temporal_pool == "attn" else None

        self.gate_type = gate_type
        self.seq_gate = SeqSharedGate(hidden, hidden_ratio=gate_hidden_ratio) if gate_type in ["seq", "seq_frame"] else None
        self.frame_gate = FrameGate(hidden, hidden_ratio=gate_hidden_ratio) if gate_type in ["frame", "seq_frame"] else None

        self.fc_dynamic = nn.Linear(hidden, num_classes_dfer)

    def forward(self, x):
        if x.dim() == 5:
            if x.shape[1] == 3 and x.shape[2] != 3:
                x = x.permute(0, 2, 1, 3, 4)  # B,C,T,H,W -> B,T,C,H,W
            b, t, c, h, w = x.shape
            x = x.reshape(b * t, c, h, w)

            outputs = self.clip(
                pixel_values=x,
                output_attentions=True,
                return_dict=True
            )
            tokens = outputs.last_hidden_state          # [B*T, 1+P, C]

            feats = outputs.pooler_output               # [B*T, C]               
            feats = feats.reshape(b, t, -1)              

            if self.seq_gate is not None:
                feats, _ = self.seq_gate(feats)

            if self.frame_gate is not None:
                feats, _ = self.frame_gate(feats)

            if self.temporal_pool == "attn":
                feats, _ = self.attn_pool(feats)
            else:
                feats = feats.mean(dim=1)

            logits = self.fc_dynamic(feats)              # [B,7]
            return logits, tokens

        raise ValueError("Expected video tensor [B,T,3,H,W]")


# ----------------------------
# Utils
# ----------------------------
def list_frames(frames_dir: str):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    names = [f for f in os.listdir(frames_dir) if f.lower().endswith(exts)]
    names.sort()
    return [os.path.join(frames_dir, n) for n in names]


def upsample_bilinear(hm_2d: np.ndarray, out_hw: int):
    t = torch.tensor(hm_2d, dtype=torch.float32)[None, None, :, :]
    t = F.interpolate(t, size=(out_hw, out_hw), mode="bilinear", align_corners=False)
    return t[0, 0].cpu().numpy()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--frames_dir", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True, help="checkpoint-best.pth or checkpoint-XX.pth")
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--display_frames", type=int, default=None, help="Number of sampled frames to display in the figure. Keeps loaded frames unchanged.")
    p.add_argument("--display_indices", type=str, default="", help="Comma-separated 1-based displayed frame indices, e.g. 1,3,5,7,9,11,13,16")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--image_size", type=int, default=224)

    p.add_argument("--temporal_pool", type=str, default="mean", choices=["mean", "attn"])
    p.add_argument("--gate_type", type=str, default="none", choices=["none", "seq", "frame", "seq_frame"])
    p.add_argument("--gate_hidden_ratio", type=float, default=0.25)

    p.add_argument("--target_class", type=int, default=-1, help="-1=predicted class else 0..6")
    p.add_argument("--alpha", type=float, default=0.45)
    p.add_argument("--cmap", type=str, default="turbo")
    p.add_argument("--pmin", type=float, default=5.0)
    p.add_argument("--pmax", type=float, default=95.0)
    p.add_argument("--gamma", type=float, default=0.7)

    p.add_argument('--moe_layers', type=int, default=6)
    p.add_argument('--moe_type', default=None)
    p.add_argument('--num_experts', default=1, type=int)
    p.add_argument('--adapter_dim', default=64, type=int)
    p.add_argument('--top_k', default=1, type=int)
    p.add_argument('--capacity_factor', default=1.0, type=float)


    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--rollout_mode", type=str, default="mean", choices=["mean", "cls"],
                   help="mean: mean-over-query rollout (recommended for fair comparison with S4D); cls: CLS-to-patch rollout")
    p.add_argument("--out", type=str, default="s4dclip_tokencam.png")
    p.add_argument("--save_dpi", type=int, default=300, help="Higher DPI for Word/doc insertion")
    p.add_argument("--panel_scale", type=float, default=4.0, help="Width/height per panel in inches")
    p.add_argument("--title_fontsize", type=int, default=16)
    p.add_argument("--frame_title_fontsize", type=int, default=11)
    return p.parse_args()


def load_ckpt(model: nn.Module, ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[CKPT] Loaded {ckpt_path} (strict=False)")
    if missing:
        print("[CKPT] Missing keys (first 20):", missing[:20])
    if unexpected:
        print("[CKPT] Unexpected keys (first 20):", unexpected[:20])

def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- Build backbone + processor ----
    clip_name = "openai/clip-vit-base-patch16"
    processor = CLIPImageProcessor.from_pretrained(clip_name)
    clip = CLIPVisionModel.from_pretrained(clip_name)
    _inject_moae_into_clip(clip, args)   # ✅ MUST match training

    # ---- Build your video classifier ----
    model = S4DClipModel(
        clip_backbone=clip,
        num_classes_dfer=7,
        temporal_pool=args.temporal_pool,
        gate_type=args.gate_type,
        gate_hidden_ratio=args.gate_hidden_ratio,
    ).to(device).eval()

    # ---- Load trained head (and any adapters/gates if in ckpt) ----
    load_ckpt(model, args.ckpt)
    # Enable gradients for visualization
    for p in model.clip.parameters():
        p.requires_grad = True


    print(f"[INFO] Loading frames from: {args.frames_dir}")
    # ---- Load frames ----
    frame_paths = list_frames(args.frames_dir)
    if not frame_paths:
        raise RuntimeError(f"No frames found in {args.frames_dir}")
    sampled_idx = np.linspace(0, len(frame_paths) - 1, args.num_frames, dtype=int).tolist()
    picked = [frame_paths[i] for i in sampled_idx]
    pil_frames = [Image.open(p).convert("RGB") for p in picked]
    T = len(pil_frames)
    print("[INFO] Sampled frame files:", [os.path.basename(p) for p in picked])

    print(f"[INFO] Loaded {T} frames. Preprocessing...")
    # ---- Preprocess to CLIP pixel_values and stack into [1,T,3,H,W] ----
    # processor returns [T,3,224,224]
    batch = processor(images=pil_frames, return_tensors="pt")
    pixel_values = batch["pixel_values"]  # [T,3,H,W]
    pixel_values = pixel_values.unsqueeze(0).to(device)  # [1,T,3,H,W]

    print("[INFO] Running forward + attention rollout...")

    with torch.no_grad():
        logits, _ = model(pixel_values)
        outputs = model.clip(
            pixel_values=pixel_values.reshape(-1, 3, args.image_size, args.image_size),
            output_attentions=True,
            return_dict=True
        )

        attentions = outputs.attentions   # tuple of [B*T, heads, N, N]
        L = len(attentions)
        BxT, H, N, _ = attentions[0].shape

        # Stack layers → [L, B*T, H, N, N]
        attn_stack = torch.stack(attentions)

        # Average heads → [L, B*T, N, N]
        attn_mean = attn_stack.mean(dim=2)

        # Add identity for residual connection
        eye = torch.eye(N, device=attn_mean.device)
        attn_mean = attn_mean + eye
        attn_mean = attn_mean / attn_mean.sum(dim=-1, keepdim=True)

        # Rollout
        rollout = attn_mean[0]
        for i in range(1, L):
            rollout = attn_mean[i] @ rollout

        if args.rollout_mode == "cls":
            token_scores = rollout[:, 0, 1:]   # [B*T, P]
            rollout_desc = "CLS-to-patch"
        else:
            token_scores = rollout[:, 1:, 1:].mean(dim=1)  # [B*T, P]
            rollout_desc = "Mean-over-query"

        Hp = args.image_size // 16
        Wp = args.image_size // 16
        cam_2d = token_scores.reshape(T, Hp, Wp).cpu().numpy()

    print(f"[STATS] rollout cam: min={cam_2d.min():.6e} max={cam_2d.max():.6e} mean={cam_2d.mean():.6e}")
    pred = int(logits.argmax(dim=-1).item())
    target = pred if args.target_class < 0 else int(args.target_class)

    # ---- Compute rollout heatmap per frame (GLOBAL normalization) ----

    # keep only positive evidence (prevents cancellation)
    cam_2d = np.maximum(cam_2d, 0)

    # global contrast stretch across ALL frames (more stable, less "all blue")
    gmin = cam_2d.min()
    gmax = cam_2d.max()
    den = (gmax - gmin) + 1e-8
    cam_2d = (cam_2d - gmin) / den

    # optional: gamma to boost contrast (try 0.7 or 0.5 if still weak)
    cam_2d = np.power(cam_2d, args.gamma)

    heatmaps = []
    for t in tqdm(range(T), desc="Heatmaps"):
        hm_up = upsample_bilinear(cam_2d[t], args.image_size)
        heatmaps.append(hm_up)

    # ---- Plot (Attention Rollout) ----
    # Row 1: Raw frames
    # Row 2: Image + Overlay
    # Row 3: Overlay only
    if args.display_indices.strip():
        raw_idx = [int(x.strip()) for x in args.display_indices.split(",") if x.strip()]
        display_idx = [i - 1 for i in raw_idx]
        bad = [i + 1 for i in display_idx if i < 0 or i >= T]
        if bad:
            raise ValueError(f"display_indices out of range for loaded frames T={T}: {bad}")
    elif args.display_frames is None or args.display_frames >= T:
        display_idx = list(range(T))
    else:
        display_idx = np.linspace(0, T - 1, args.display_frames, dtype=int).tolist()

    nrows, ncols = 3, len(display_idx)
    fig = plt.figure(figsize=(ncols * args.panel_scale, nrows * args.panel_scale), constrained_layout=False)

    for col, t in enumerate(display_idx):
        raw = pil_frames[t]
        hm  = heatmaps[t]

        # Row 1: Raw
        ax = plt.subplot(nrows, ncols, 0 * ncols + col + 1)
        ax.imshow(raw)
        ax.axis("off")
        ax.set_title(f"F{t+1}", fontsize=args.frame_title_fontsize)

        # Row 2: Image + Overlay
        ax = plt.subplot(nrows, ncols, 1 * ncols + col + 1)
        ax.imshow(raw)
        ax.imshow(hm, alpha=args.alpha, cmap=args.cmap)
        ax.axis("off")

        # Row 3: Overlay only
        ax = plt.subplot(nrows, ncols, 2 * ncols + col + 1)
        ax.imshow(hm, cmap=args.cmap)
        ax.axis("off")

    #plt.suptitle(
    #    f"S4DClip - Attention Rollout ({rollout_desc})\n"
    #    f"Predicted Emotion: {EMO_LABELS_7[pred]} | "
     #   f"Temporal Pooling: {args.temporal_pool} | "
      #  f"Gate: {args.gate_type} | "
      #  f"Clip ID: {os.path.basename(args.frames_dir)} | Gamma: {args.gamma}\n"
      #  "Row 1: Raw Frames | Row 2: Image + Overlay | Row 3: Overlay Only",
      #  fontsize=args.title_fontsize,
     #   y=0.98
   # )

    plt.tight_layout(rect=[0, 0, 1, 0.94], pad=1.0, w_pad=0.6, h_pad=0.8)
    plt.savefig(args.out, dpi=args.save_dpi, bbox_inches="tight")
    print(f"[DONE] Saved: {args.out}")
    print(f"[TIME] {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()