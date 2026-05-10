import sys
import os
startup_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, startup_dir)

import argparse
import datetime
import json
import random
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from transformers import CLIPVisionModel, CLIPImageProcessor
import types  # monkey-patching encoder block forward

from s4d.engine_for_finetuning import (
    train_one_epoch, validation_one_epoch, sfer_validation_one_epoch, final_test, merge
)

from utils.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.utils import ModelEma

from utils.optim_factory import create_optimizer, get_parameter_groups, LayerDecayValueAssigner
from datasets import build_dataset
from utils import NativeScalerWithGradNormCount as NativeScaler
from utils import multiple_samples_collate
import utils as utils

from data.torch_dataset import TorchDataset
from data.concat_dataset import ConcatDataset
from data.transforms.cutmixup import CutMixUp
from data.api import DefaultOmnivoreCollator
from sfer import build_dataset as build_sfer_dataset


# -------------------------
# MoAE adapter import helper
# -------------------------
def _import_moae_class():
    """
    Tries a few common import paths used in S4D/S4D++ repos.
    If none exist, falls back to a tiny MLP adapter so the script still runs.
    """
    candidates = [
        ("model", "SparseMoAE"),
        ("models", "SparseMoAE"),
        ("s4d.model", "SparseMoAE"),
        ("s4d.models", "SparseMoAE"),
        ("s4d.videomae", "SparseMoAE"),
        ("s4d.videomae", "SparseMoAEAdapter"),
    ]
    for mod, name in candidates:
        try:
            m = __import__(mod, fromlist=[name])
            return getattr(m, name)
        except Exception:
            pass

    class FallbackAdapter(nn.Module):
        def __init__(self, hidden_dim: int, num_experts: int = 1, adapter_dim: int = 64, **_):
            super().__init__()
            # simple bottleneck adapter; ignores num_experts
            self.down = nn.Linear(hidden_dim, adapter_dim)
            self.act = nn.GELU()
            self.up = nn.Linear(adapter_dim, hidden_dim)

        def forward(self, x):
            return self.up(self.act(self.down(x)))

    return FallbackAdapter


SparseMoAE = _import_moae_class()


#  CLIP + MoAE wrapper model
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

        # Attach adapter
        import inspect
        print("SparseMoAE init:", inspect.signature(SparseMoAE.__init__))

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

class TemporalAttnPool(nn.Module):
    """
    Input : feats [B, T, D]
    Output: pooled [B, D]
    """
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, feats):
        if feats.dim() == 2:          # [B, D]
            feats = feats.unsqueeze(1) # [B, 1, D]
        attn_logits = self.score(feats).squeeze(-1)  # [B, T]
        attn = torch.softmax(attn_logits, dim=1)
        pooled = (feats * attn.unsqueeze(-1)).sum(dim=1)
        return pooled, attn

class SeqSharedGate(nn.Module):
    """
    Sequence-level shared mask gate:
      feats: [B, T, D]
      returns gated feats: [B, T, D] and mask m: [B, D]
    """
    def __init__(self, dim: int, hidden_ratio: float = 0.25):
        super().__init__()
        hidden = max(1, int(dim * hidden_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, feats):
        # feats: [B, T, D]
        x_bar = feats.mean(dim=1)                 # [B, D]

        m = torch.sigmoid(self.mlp(x_bar))        #sigmoid

        feats = feats * m.unsqueeze(1)            # broadcast over T
        return feats, m

class FrameGate(nn.Module):
    """
    Frame-level gate:
      feats: [B, T, D]
      returns gated feats: [B, T, D] and per-frame masks m: [B, T, D]
    """
    def __init__(self, dim: int, hidden_ratio: float = 0.25):
        super().__init__()
        hidden = max(1, int(dim * hidden_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, feats):
        # feats: [B, T, D]
        m = torch.sigmoid(self.mlp(feats))   # [B, T, D]
        feats = feats * m                    # elementwise
        return feats, m


class S4DClipModel(nn.Module):
    """
    Drop-in model that:
      - Uses CLIP ViT-B/16 visual encoder as backbone
      - Optionally injects MoAE into selected transformer blocks
      - Has two heads:
          * fc_static  : SFER (image) classification
          * fc_dynamic : DFER (video) classification
    Forward rules:
      - 5D input  [B, T, C, H, W] => run CLIP per-frame, mean pool over T, then fc_dynamic
      - 4D input  [B, C, H, W]    => run CLIP, then fc_static
    """

    def __init__(self, clip_backbone: CLIPVisionModel, num_classes_sfer: int, num_classes_dfer: int, temporal_pool: str = "mean", gate_type: str = "none", gate_hidden_ratio: float = 0.25, frame_gate_smooth=0.0, frame_gate_smooth_norm="l1", log_gate_stats=False):
        super().__init__()
        self.clip = clip_backbone
        hidden = clip_backbone.config.hidden_size

        self.temporal_pool = temporal_pool
        self.attn_pool = TemporalAttnPool(hidden) if temporal_pool == "attn" else None

        # Seq Gate (sequence-level shared mask) + Frame Level Gate
        self.gate_type = gate_type
        self.seq_gate = SeqSharedGate(hidden, hidden_ratio=gate_hidden_ratio) if gate_type in ["seq", "seq_frame"] else None
        self.frame_gate = FrameGate(hidden, hidden_ratio=gate_hidden_ratio) if gate_type in ["frame", "seq_frame"] else None

        self.frame_gate_smooth = float(frame_gate_smooth)
        self.frame_gate_smooth_norm = frame_gate_smooth_norm

        self.log_gate_stats = bool(log_gate_stats)
        self._gate_stats = {}
        self._gate_stats_count = 0

        self.fc_static = nn.Linear(hidden, num_classes_sfer)
        self.fc_dynamic = nn.Linear(hidden, num_classes_dfer)


    @torch.no_grad()
    def _maybe_norm_stats(self):
        # helpful for debugging (processor normalization lives outside the model)
        return None


    def forward(self, x):
        # video
        if x.dim() == 5:
            # accept either [B,T,C,H,W] or [B,C,T,H,W]
            # if second dim is 3 => likely B,C,T,H,W
            if x.shape[1] == 3 and x.shape[2] != 3:
                x = x.permute(0, 2, 1, 3, 4)  # B,C,T,H,W -> B,T,C,H,W

            # if third dim is 3 => already B,T,C,H,W
            # (optional sanity check)
            assert x.shape[2] == 3, f"Expected 3 channels after permute, got shape {tuple(x.shape)}"

            b, t, c, h, w = x.shape
            x = x.reshape(b * t, c, h, w)

            outputs = self.clip(pixel_values=x)
            feats = outputs.pooler_output          # [B*T, D]
            feats = feats.reshape(b, t, -1)        # [B, T, D]

            # ---- sequence-level shared gate ----
            if self.seq_gate is not None:
                with torch.cuda.amp.autocast(enabled=False):
                    feats_fp32 = feats.float()
                    feats_fp32, m = self.seq_gate(feats_fp32)   # apply mask once
                feats = feats_fp32.to(feats.dtype)
                self._update_gate_stats("seq_gate", m)

            aux_loss = None

            #Frame level gate
            if self.frame_gate is not None:
                feats, m_frame = self.frame_gate(feats)   # m_frame: [B, T, D]
                self._update_gate_stats("frame_gate", m_frame)

                # temporal smoothness regularization on mask
                if self.training and self.frame_gate_smooth > 0 and m_frame.shape[1] > 1:
                    dm = m_frame[:, 1:, :] - m_frame[:, :-1, :]  # [B, T-1, D]
                    if self.frame_gate_smooth_norm == "l2":
                        reg = (dm ** 2).mean()
                    else:  # "l1"
                        reg = dm.abs().mean()
                    aux_loss = self.frame_gate_smooth * reg #aux_loss = self.frame_gate_smooth * reg, return raw reg and let engine scale it cause engine already multiples output [1] *0.05

                    if self.training and (
                        not torch.distributed.is_initialized()
                        or torch.distributed.get_rank() == 0
                    ):
                        if not hasattr(self, "_printed_aux"):
                            print("aux_loss:", float(aux_loss))
                            self._printed_aux = True




            if self.temporal_pool == "attn":
                feats, _attn = self.attn_pool(feats)   # [B, D]
            else:
                feats = feats.mean(dim=1)  # [B, D]

            logits = self.fc_dynamic(feats)
            return (logits, aux_loss) if aux_loss is not None else logits

        # image
        outputs = self.clip(pixel_values=x)
        feats = outputs.pooler_output
        return self.fc_static(feats)

    def _update_gate_stats(self, name: str, m: torch.Tensor):
        """
        m: mask tensor, e.g. [B, D] for seq gate or [B, T, D] for frame gate
        Accumulates sums so we can log epoch-averaged stats.
        """
        if (not self.log_gate_stats) or (not self.training):
            return

        # Detach to avoid autograd overhead
        with torch.no_grad():
            m = m.detach()
            stats = {
                f"{name}_mean": float(m.mean().item()),
                f"{name}_std": float(m.std(unbiased=False).item()),
                f"{name}_min": float(m.min().item()),
                f"{name}_max": float(m.max().item()),
            }

            # initialize
            if not self._gate_stats:
                self._gate_stats = {k: 0.0 for k in stats.keys()}
                self._gate_stats_count = 0

            for k, v in stats.items():
                self._gate_stats[k] += v
            self._gate_stats_count += 1


    def get_gate_stats(self, reset: bool = True):
        """
        Returns epoch-averaged gate stats.
        """
        if (not self._gate_stats) or self._gate_stats_count == 0:
            return {}

        out = {k: (v / self._gate_stats_count) for k, v in self._gate_stats.items()}

        if reset:
            self._gate_stats = {}
            self._gate_stats_count = 0

        return out

    # ---- compatibility helpers used by existing training code ----
    def no_weight_decay(self):
        return set()

    def get_num_layers(self):
        return int(getattr(self.clip.config, "num_hidden_layers", 12))


def get_args():
    parser = argparse.ArgumentParser('S4D++ fine-tuning with CLIP ViT-B/16 backbone', add_help=False)

    # Training
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--epochs', default=30, type=int)
    parser.add_argument('--update_freq', default=1, type=int)
    parser.add_argument('--save_ckpt_freq', default=100, type=int)

    # CLIP backbone
    parser.add_argument('--clip_model_name', default='openai/clip-vit-base-patch16', type=str)
    parser.add_argument('--freeze_clip', action='store_true',
                        help='Freeze CLIP backbone params')
    parser.add_argument('--unfreeze_last_n', type=int, default=0,
                        help='Optionally unfreeze last N CLIP transformer blocks.')
    parser.add_argument('--use_clip_preprocess', action='store_true', default=True,
                        help='Set args.mean/std/input_size to CLIP processor values (dataset code must read these).')
    parser.add_argument('--temporal_pool', default='mean', choices=['mean', 'attn'],
                        help='Temporal pooling over DFER frame features: mean or attention.')
    parser.add_argument('--gate_type', default='none',
                        choices=['none', 'seq', 'frame', 'seq_frame'],
                        help='Ablation gate type: none | seq | frame | seq_frame')
    parser.add_argument('--gate_hidden_ratio', type=float, default=0.25,
                        help='Hidden ratio for gate MLP (used by seq and/or frame gate)')
    parser.add_argument('--frame_gate_smooth', type=float, default=0.0,
                        help='Temporal smoothness weight for frame gate (0 disables).')
    parser.add_argument('--frame_gate_smooth_norm', default='l1', choices=['l1', 'l2'],
                        help='Smoothness norm on consecutive masks.')
    parser.add_argument('--log_gate_stats', action='store_true',
                    help='Log sequence/frame gate mask statistics (mean/std/min/max) to log.txt')




    # MoE / MoAE (kept to match your existing CLI)
    parser.add_argument('--moe_layers', type=int, default=6, help='If int: start idx (inclusive) for MoAE injection.')
    parser.add_argument('--moe_type', default=None,
                        choices=['sparse_moae','moe_lora','moe_adapters','moe_adapters2','MTL',
                                 'sparse','sparse_with_capacity','simple', None],
                        help='Adapter/MoE type (repo-dependent).')
    parser.add_argument('--num_experts', default=1, type=int, help='num of experts / adapters')
    parser.add_argument('--adapter_dim', default=64, type=int, help='bottleneck dim for adapters (if used)')
    parser.add_argument('--lora_rank', default=16, type=int)
    parser.add_argument('--lora_alpha', default=16, type=int)
    parser.add_argument('--top_k', default=1, type=int)
    parser.add_argument('--capacity_factor', default=1.0, type=float)
    parser.add_argument('--aux_loss_coeff', type=float, default=1e-3)

    parser.add_argument('--disable_eval_during_finetuning', action='store_true', default=False)
    parser.add_argument('--model_ema', action='store_true', default=False)
    parser.add_argument('--model_ema_decay', type=float, default=0.9999)
    parser.add_argument('--model_ema_force_cpu', action='store_true', default=False)

    # Optim
    parser.add_argument('--opt', default='adamw', type=str)
    parser.add_argument('--opt_eps', default=1e-8, type=float)
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+')
    parser.add_argument('--clip_grad', type=float, default=None)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--weight_decay_end', type=float, default=None)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--layer_decay', type=float, default=0.75)
    parser.add_argument('--warmup_lr', type=float, default=1e-6)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--warmup_steps', type=int, default=-1)

    # Augmentation
    parser.add_argument('--color_jitter', type=float, default=0.4)
    parser.add_argument('--num_sample', type=int, default=2)
    parser.add_argument('--aa', type=str, default='rand-m7-n4-mstd0.5-inc1')
    parser.add_argument('--smoothing', type=float, default=0.1)
    parser.add_argument('--train_interpolation', type=str, default='bicubic')
    parser.add_argument('--augment', action='store_true', default=True)
    parser.set_defaults(augment=True)

    # Eval
    parser.add_argument('--crop_pct', type=float, default=None)
    parser.add_argument('--short_side_size', type=int, default=224)
    parser.add_argument('--test_num_segment', type=int, default=5)
    parser.add_argument('--test_num_crop', type=int, default=3)

    # Random Erase
    parser.add_argument('--reprob', type=float, default=0.25)
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--resplit', action='store_true', default=False)

    # Mixup (video side uses timm Mixup; image side uses CutMixUp)
    parser.add_argument('--mixup', type=float, default=0.8)
    parser.add_argument('--cutmix', type=float, default=1.0)
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup_prob', type=float, default=1.0)
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5)
    parser.add_argument('--mixup_mode', type=str, default='batch')

    # Finetuning / checkpoints
    parser.add_argument('--finetune', default='', help='Optional checkpoint to load (adapters/heads).')
    parser.add_argument('--model_key', default='model|module', type=str)
    parser.add_argument('--model_prefix', default='', type=str)
    parser.add_argument('--init_scale', default=0.001, type=float)
    parser.add_argument('--mode', default='joint', choices=['joint', 'sfer', 'dfer'], type=str)

    # Dataset
    parser.add_argument('--data_path', default='/path/to/list_kinetics-400', type=str)
    parser.add_argument('--train_label_path', default='/path/to/list_kinetics-400/train.csv', type=str)
    parser.add_argument('--test_label_path', default='/path/to/list_kinetics-400/test.csv', type=str)
    parser.add_argument('--eval_data_path', default=None, type=str)
    parser.add_argument('--nb_classes', default=400, type=int)
    parser.add_argument('--imagenet_default_mean_and_std', default=True, action='store_true')
    parser.add_argument('--num_segments', type=int, default=1)
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--sampling_rate', type=int, default=4)
    parser.add_argument('--input_size', default=224, type=int)

    parser.add_argument('--data_set', default='Kinetics-400',
                        choices=['Kinetics-400', 'SSV2', 'UCF101', 'HMDB51', 'image_folder',
                                 'DFEW', 'FERV39k', 'MAFW', 'RAVDESS', 'CREMA-D', 'ENTERFACE', 'CELEBV-TEXT'],
                        type=str)
    parser.add_argument('--sfer_data_set', default='affectnet-7',
                        choices=['affectnet-7', 'affectnet-8', 'RAF-DB'],
                        type=str)
    parser.add_argument('--sfer_data_rate', default=1.0, type=float)
    parser.add_argument('--dfer_data_rate', default=1.0, type=float)
    parser.add_argument('--oversamplering', action='store_true', default=False,
                        help='oversamplering for imbalance dataset (your existing flag)')

    # I/O
    parser.add_argument('--output_dir', default='', type=str)
    parser.add_argument('--log_dir', default=None, type=str)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', type=str)
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--no_auto_resume', action='store_false', dest='auto_resume')
    parser.set_defaults(auto_resume=True)

    parser.add_argument('--save_ckpt', action='store_true')
    parser.add_argument('--no_save_ckpt', action='store_false', dest='save_ckpt')
    parser.set_defaults(save_ckpt=True)

    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--dist_eval', action='store_true', default=False)
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # Distributed
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://', type=str)
    parser.add_argument('--enable_deepspeed', action='store_true', default=False)

    # Metrics
    parser.add_argument('--val_metric', type=str, default='acc1',
                        choices=['acc1', 'acc5', 'war', 'uar', 'weighted_f1', 'micro_f1', 'macro_f1', 'loss'])

    # Misc
    parser.add_argument('--depth', default=None, type=int)
    parser.add_argument('--save_feature', action='store_true', default=False)
    parser.add_argument('--use_3d_face', action='store_true', default=False)

    known_args, _ = parser.parse_known_args()
    if known_args.enable_deepspeed:
        try:
            import deepspeed
            parser = deepspeed.add_config_arguments(parser)
            ds_init = deepspeed.initialize
        except Exception:
            print("Please 'pip install deepspeed'")
            exit(0)
    else:
        ds_init = None

    return parser.parse_args(), ds_init


def _set_clip_preprocess_defaults(args, processor: CLIPImageProcessor):
    """
    Best-effort: expose CLIP preprocessing stats through args so your dataset pipeline can use them.
    Your dataset code must read args.mean/args.std or args.imagenet_default_mean_and_std to actually apply.
    """
    if not args.use_clip_preprocess:
        return
    try:
        clip_mean = processor.image_mean
        clip_std  = processor.image_std

        # CLIPImageProcessor uses .size (not .image_size)
        # Usually: {'shortest_edge': 224}
        if isinstance(processor.size, dict):
            img_size = processor.size.get("shortest_edge", 224)
        else:
            img_size = int(processor.size)

        args.input_size = int(img_size)
        args.short_side_size = int(img_size)
        args.imagenet_default_mean_and_std = False
        args.mean = clip_mean
        args.std = clip_std
        print(f"[CLIP] Using CLIPImageProcessor mean/std + input_size={args.input_size}")
    except Exception as e:
        print(f"[CLIP] Warning: could not read processor stats: {e}")


def _build_clip_model(args, num_classes_sfer: int, num_classes_dfer: int):
    # Load CLIP backbone + processor
    processor = CLIPImageProcessor.from_pretrained(args.clip_model_name)
    clip = CLIPVisionModel.from_pretrained(args.clip_model_name)

    # Freeze backbone by default
    if args.freeze_clip:
        for p in clip.parameters():
            p.requires_grad = False

        # Optionally unfreeze last N layers
        if args.unfreeze_last_n and args.unfreeze_last_n > 0:
            n = int(args.unfreeze_last_n)
            for block in clip.vision_model.encoder.layers[-n:]:
                for p in block.parameters():
                    p.requires_grad = True
            print(f"[CLIP] Unfroze last {n} transformer blocks.")

    # Inject MoAE adapters if requested
    _inject_moae_into_clip(clip, args)

    # Heads (trainable)
    model = S4DClipModel(
            clip, 
            num_classes_sfer=num_classes_sfer, 
            num_classes_dfer=num_classes_dfer, 
            temporal_pool=args.temporal_pool,
            gate_type=args.gate_type,
            gate_hidden_ratio=args.gate_hidden_ratio,
            frame_gate_smooth=args.frame_gate_smooth,
            frame_gate_smooth_norm=args.frame_gate_smooth_norm,
            log_gate_stats=args.log_gate_stats,
    )

    # Ensure newly attached adapters are trainable (even if clip was frozen)
    for layer in clip.vision_model.encoder.layers:
        if hasattr(layer, "moae"):
            for p in layer.moae.parameters():
                p.requires_grad = True

    return model, processor


def _load_checkpoint_if_any(args, model: nn.Module):
    """
    Load adapter/head weights from args.finetune (optional).
    This is intentionally permissive (strict=False) because:
      - CLIP backbone keys differ from timm checkpoints
      - you may only want to reuse heads/adapters or resume training
    """
    if not args.finetune:
        return

    if args.finetune.startswith("https"):
        checkpoint = torch.hub.load_state_dict_from_url(args.finetune, map_location="cpu", check_hash=True)
    else:
        checkpoint = torch.load(args.finetune, map_location="cpu")

    checkpoint_model = None
    for model_key in args.model_key.split("|"):
        if model_key in checkpoint:
            checkpoint_model = checkpoint[model_key]
            print(f"Load state_dict by model_key = {model_key}")
            break
    if checkpoint_model is None:
        checkpoint_model = checkpoint

    # try a few key normalizations from your original script
    all_keys = list(checkpoint_model.keys())
    new_dict = OrderedDict()
    for k in all_keys:
        if k.startswith("module."):
            new_dict[k[len("module."):]] = checkpoint_model[k]
        else:
            new_dict[k] = checkpoint_model[k]

    missing, unexpected = model.load_state_dict(new_dict, strict=False)
    print(f"[CKPT] Loaded {args.finetune} (strict=False)")
    if missing:
        print(f"[CKPT] Missing keys (first 20): {missing[:20]}")
    if unexpected:
        print(f"[CKPT] Unexpected keys (first 20): {unexpected[:20]}")


def main(local_rank, nprocs, args, ds_init):
    args.local_rank = local_rank
    args.world_size = nprocs
    utils.init_distributed_mode(args)

    if ds_init is not None:
        utils.create_ds_config(args)

    if args.sfer_data_set.startswith('affectnet'):
        args.oversamplering = True
        print(f"Using oversamplering for {args.sfer_data_set} dataset")

    print(args)

    device = torch.device(args.device)

    # Reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    #CLIP Normalization: Before build dataset
    dummy_processor = CLIPImageProcessor.from_pretrained(args.clip_model_name)
    _set_clip_preprocess_defaults(args, dummy_processor)

    # Datasets
    if args.eval:
        print("[EVAL MODE] Building test dataset only.")
        dataset_train = None
        sfer_dataset_train = None
        dataset_val = None
        sfer_dataset_val = None

        dataset_test, args.nb_classes = build_dataset(
            is_train=False, test_mode=True, args=args
        )

    else:
        dataset_train, args.nb_classes = build_dataset(
            is_train=True, test_mode=False, args=args
        )

        sfer_dataset_train, sfer_nb_classes = build_sfer_dataset(
            is_train=True, test_mode=False, args=args
        )

        if args.disable_eval_during_finetuning:
            dataset_val = sfer_dataset_val = None
        else:
            dataset_val, _ = build_dataset(
                is_train=False, test_mode=False, args=args
            )
            sfer_dataset_val, _ = build_sfer_dataset(
                is_train=False, test_mode=False, args=args
            )

        dataset_test, _ = build_dataset(
            is_train=False, test_mode=True, args=args
        )

    # Samplers
    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()

    if args.dist_eval and dataset_val is not None:
        if len(dataset_val) % num_tasks != 0:
            print("Warning: eval dataset not divisible by process number; duplicates will be added.")
        sampler_val = torch.utils.data.DistributedSampler(dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        sampler_test = torch.utils.data.DistributedSampler(dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        sfer_sampler_val = torch.utils.data.DistributedSampler(sfer_dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False) if sfer_dataset_val is not None else None
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val) if dataset_val is not None else None
        sampler_test = torch.utils.data.DistributedSampler(dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=False) if dataset_test is not None else None
        sfer_sampler_val = torch.utils.data.SequentialSampler(sfer_dataset_val) if sfer_dataset_val is not None else None

    # Logging
    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None

    # Collate
    collate_func = partial(multiple_samples_collate, fold=False) if args.num_sample > 1 else None

    # TorchDataset wrappers (your existing omni-collators)
    data_loader_train = None  # important default

    if not args.eval:
        # TorchDataset wrappers (your existing omni-collators)
        data_video = TorchDataset(
            dataset=dataset_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=args.pin_mem,
            drop_last=True,
            collate_fn=DefaultOmnivoreCollator(output_key='video'),
        )

        batch_transforms = None
        if sfer_dataset_train:
            batch_transforms = CutMixUp(
                mixup_alpha=args.mixup,
                cutmix_alpha=args.cutmix,
                prob=args.mixup_prob,
                switch_prob=args.mixup_switch_prob,
                mode=args.mixup_mode,
                correct_lam=True,
                label_smoothing=args.smoothing,
                num_classes=sfer_nb_classes,
            )

        data_image = TorchDataset(
            dataset=sfer_dataset_train,
            batch_size=args.batch_size * 2,
            num_workers=args.num_workers,
            shuffle=True,
            pin_memory=args.pin_mem,
            drop_last=True,
            collate_fn=DefaultOmnivoreCollator(output_key='image', batch_transforms=batch_transforms),
            oversamplering=args.oversamplering,
        )

        if args.mode == 'joint':
            data_loader_train = ConcatDataset(
                datasets=[data_video, data_image],
                max_steps='sum',
                repeat_factors=[args.dfer_data_rate, args.sfer_data_rate],
            )
        elif args.mode == 'sfer':
            data_loader_train = ConcatDataset(
                datasets=[data_image], max_steps='sum', repeat_factors=[args.sfer_data_rate]
            )
            dataset_val = None
            dataset_test = None
        else:  # dfer
            data_loader_train = data_video
            sfer_dataset_val = None


    # Eval loaders
    data_loader_val = None
    if dataset_val is not None and sampler_val is not None:
        data_loader_val = torch.utils.data.DataLoader(
            dataset_val,
            sampler=sampler_val,
            batch_size=int(1.5 * args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )

    sfer_data_loader_val = None
    if sfer_dataset_val is not None and sfer_sampler_val is not None:
        sfer_data_loader_val = torch.utils.data.DataLoader(
            sfer_dataset_val,
            sampler=sfer_sampler_val,
            batch_size=int(1.5 * args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )

    data_loader_test = None
    if dataset_test is not None and sampler_test is not None:
        data_loader_test = torch.utils.data.DataLoader(
            dataset_test,
            sampler=sampler_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
        )

    # Mixup for DFER side (timm)
    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0.0 or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob,
            switch_prob=args.mixup_switch_prob,
            mode=args.mixup_mode,
            label_smoothing=args.smoothing,
            num_classes=args.nb_classes,
        )

    # Build CLIP model + set preprocessing defaults
    # NOTE: dataset pipeline must actually use args.mean/args.std (if you enable --use_clip_preprocess).
    # If  dataset code currently always uses ImageNet stats, you should update its transforms accordingly.
    

    print(f"[MODEL] CLIP backbone: {args.clip_model_name}")
    print(f"[MODEL] moe_type={args.moe_type} moe_layers={args.moe_layers} num_experts={args.num_experts} top_k={args.top_k} adapter_dim={args.adapter_dim}")
    
    #Eval Mode=DFER only
    if args.mode == "dfer":
        # SFER head won't be used; pick a consistent value to build the module
        sfer_nb_classes = 7 if args.sfer_data_set == "affectnet-7" else 8 if args.sfer_data_set == "affectnet-8" else 7

    model, processor = _build_clip_model(args, num_classes_sfer=sfer_nb_classes, num_classes_dfer=args.nb_classes)
    _load_checkpoint_if_any(args, model)

    model.to(device)

    # EMA
    model_ema = None
    if args.model_ema:
        model_ema = ModelEma(
            model,
            decay=args.model_ema_decay,
            device='cpu' if args.model_ema_force_cpu else '',
            resume='',
        )
        print(f"Using EMA with decay = {args.model_ema_decay:.8f}")

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Model = %s" % str(model_without_ddp))
    print(f'number of trainable params: {n_parameters / 1e6:.3f} M')

    # EVAL-ONLY EARLY RETURN
    if args.eval:
        # Load checkpoint specified by --resume (your _load_checkpoint_if_any only uses --finetune)
        if args.resume:
            ckpt = torch.load(args.resume, map_location="cpu")
            state = ckpt.get("model", ckpt)
            missing, unexpected = model_without_ddp.load_state_dict(state, strict=False)
            if global_rank == 0:
                print(f"[RESUME] Loaded {args.resume} (strict=False)")
                if missing:
                    print("[RESUME] Missing keys (first 20):", missing[:20])
                if unexpected:
                    print("[RESUME] Unexpected keys (first 20):", unexpected[:20])

        assert data_loader_test is not None, "data_loader_test is None in eval mode!"

        preds_file = os.path.join(args.output_dir, str(global_rank) + ".txt")
        _ = final_test(data_loader_test, model, device, preds_file, save_feature=args.save_feature)

        torch.distributed.barrier()
        if global_rank == 0:
            print("Start merging results...")
            final_top1, final_top5, pred_dict = merge(args.output_dir, num_tasks, args)
            print(f"Accuracy on {len(dataset_test)} test videos: Top-1: {final_top1:.2f}%, Top-5: {final_top5:.2f}%")

            from sklearn.metrics import confusion_matrix, f1_score
            preds, labels = pred_dict["pred"], pred_dict["label"]
            # Cross dataset remap: FERV39K -> DFEW
            if args.data_set == "FERV39k":
                ferv_to_dfew = {
                    0: 3,
                    1: 5,
                    2: 6,
                    3: 0,
                    4: 2,
                    5: 1,
                    6: 4,
                }
                labels = np.array([ferv_to_dfew[l] for l in labels])
            conf_mat = confusion_matrix(y_pred=preds, y_true=labels)
            class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
            uar = np.mean(class_acc)
            war = conf_mat.trace() / conf_mat.sum()
            weighted_f1 = f1_score(y_pred=preds, y_true=labels, average="weighted")
            micro_f1 = f1_score(y_pred=preds, y_true=labels, average="micro")
            macro_f1 = f1_score(y_pred=preds, y_true=labels, average="macro")
            print(f"UAR: {uar:.2%}, WAR: {war:.2%}")
            print(f"Weighted F1: {weighted_f1:.4f}, micro F1: {micro_f1:.4f}, macro F1: {macro_f1:.4f}")
            
            import pandas as pd
            df = pd.DataFrame(pred_dict)
            df.to_csv(os.path.join(args.output_dir, "pred.csv"), index=False)
            print(f"[EVAL] Saved pred.csv to {os.path.join(args.output_dir, 'pred.csv')}")

        return

    total_batch_size = args.batch_size * args.update_freq * utils.get_world_size()
    num_training_steps_per_epoch = len(data_loader_train.get_loader(epoch=0)) // args.update_freq

    # Scale LR as in your original script
    args.lr = args.lr * total_batch_size / 8
    args.min_lr = args.min_lr * total_batch_size / 256
    args.warmup_lr = args.warmup_lr * total_batch_size / 256
    print(f"LR = {args.lr:.8f}")
    print(f"Batch size = {total_batch_size}")
    print(f"Update frequent = {args.update_freq}")
    print(f"Number of training examples = {len(dataset_train)}")
    print(f"Number of training steps per epoch = {num_training_steps_per_epoch}")

    # Layer decay assigner (optional)
    if args.layer_decay < 1.0:
        num_layers = model_without_ddp.get_num_layers()
        assigner = LayerDecayValueAssigner(list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)))
        print("Assigned values = %s" % str(assigner.values))
    else:
        assigner = None

    # Optimizer / scaler
    try:
        skip_weight_decay_list = model.no_weight_decay()
    except Exception:
        skip_weight_decay_list = None
    print("Skip weight decay list: ", skip_weight_decay_list)

    if args.enable_deepspeed:
        # deepspeed path unchanged; still uses only trainable params when building groups
        loss_scaler = None
        optimizer_params = get_parameter_groups(
            model,
            args.weight_decay,
            skip_weight_decay_list,
            assigner.get_layer_id if assigner is not None else None,
            assigner.get_scale if assigner is not None else None,
        )
        model, optimizer, _, _ = ds_init(
            args=args,
            model=model,
            model_parameters=optimizer_params,
            dist_init_required=not args.distributed,
        )
        assert model.gradient_accumulation_steps() == args.update_freq
    else:
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
            model_without_ddp = model.module

        # IMPORTANT: only train params with requires_grad=True (CLIP is mostly frozen)
        trainable_params = [p for p in model_without_ddp.parameters() if p.requires_grad]
        if len(trainable_params) == 0:
            raise RuntimeError("No trainable parameters found. Did you freeze everything accidentally?")

        # Use your existing optimizer factory so existing CLI flags still work
        optimizer = create_optimizer(
            args,
            model_without_ddp,
            skip_list=skip_weight_decay_list,
            get_num_layer=assigner.get_layer_id if assigner is not None else None,
            get_layer_scale=assigner.get_scale if assigner is not None else None,
        )
        loss_scaler = NativeScaler()

    # LR schedule
    print("Use step level LR scheduler!")
    lr_schedule_values = utils.cosine_scheduler(
        args.lr,
        args.min_lr,
        args.epochs,
        num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs,
        warmup_steps=args.warmup_steps,
    )
    if args.weight_decay_end is None:
        args.weight_decay_end = args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.epochs,
        num_training_steps_per_epoch,
    )
    print("Max WD = %.7f, Min WD = %.7f" % (max(wd_schedule_values), min(wd_schedule_values)))

    # Criterion
    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.0:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    print("criterion = %s" % str(criterion))

    # Auto-resume (unchanged)
    utils.auto_load_model(
        args=args,
        model=model,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
        model_ema=model_ema,
    )

    # Eval-only
    if args.eval:
        preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
        test_stats = final_test(data_loader_test, model, device, preds_file, save_feature=args.save_feature)
        torch.distributed.barrier()
        if global_rank == 0:
            print("Start merging results...")
            final_top1, final_top5, pred_dict = merge(args.output_dir, num_tasks, args)
            print(f"Accuracy on {len(dataset_test)} test videos: Top-1: {final_top1:.2f}%, Top-5: {final_top5:.2f}%")

            from sklearn.metrics import confusion_matrix, f1_score
            preds, labels = pred_dict['pred'], pred_dict['label']
            print(f'Total test samples: {len(preds)}')
            conf_mat = confusion_matrix(y_pred=preds, y_true=labels)
            print(f'Confusion Matrix:\n{conf_mat}')
            class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
            print(f"Class Accuracies: {[f'{i:.2%}' for i in class_acc]}")
            uar = np.mean(class_acc)
            war = conf_mat.trace() / conf_mat.sum()
            print(f'UAR: {uar:.2%}, WAR: {war:.2%}')
            weighted_f1 = f1_score(
                y_pred=preds, y_true=labels, average='weighted')
            micro_f1 = f1_score(y_pred=preds, y_true=labels, average='micro')
            macro_f1 = f1_score(y_pred=preds, y_true=labels, average='macro')
            print(
                f'Weighted F1: {weighted_f1:.4f}, micro F1: {micro_f1:.4f}, macro F1: {macro_f1:.4f}')

            if args.output_dir and utils.is_main_process():
                with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    f.write(f'Final UAR: {uar:.2%}, Final WAR: {war:.2%}\n')
                    f.write(f'Final Confusion Matrix:\n{conf_mat}\n')
                    f.write(
                        f'Final Class Accuracies: {[f"{i:.2%}" for i in class_acc]}\n')
                    f.write(
                        f'Final Weighted F1: {weighted_f1:.4f}, Final Micro F1: {micro_f1:.4f}, Final Macro F1: {macro_f1:.4f}\n')

                import pandas as pd
                df = pd.DataFrame(pred_dict)
                df.to_csv(os.path.join(
                    args.output_dir, 'pred.csv'), index=False)
        exit(0)

    # Training loop
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    best_metric = -1e8 if args.val_metric != 'loss' else 1e8
    sfer_best_metric = -1e8 if args.val_metric != 'loss' else 1e8
    best_epoch, sfer_best_epoch = None, None

    for epoch in range(args.start_epoch, args.epochs):
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch * args.update_freq)

        train_stats = train_one_epoch(
            model,
            criterion,
            data_loader_train.get_loader(epoch=epoch),
            optimizer,
            device,
            epoch,
            loss_scaler,
            args.clip_grad,
            model_ema,
            mixup_fn,
            log_writer=log_writer,
            start_steps=epoch * num_training_steps_per_epoch,
            aux_loss_coeff=args.aux_loss_coeff,
            lr_schedule_values=lr_schedule_values,
            wd_schedule_values=wd_schedule_values,
            num_training_steps_per_epoch=num_training_steps_per_epoch,
            update_freq=args.update_freq,
        )

        # === Pull gate stats (epoch-averaged) ===
        if hasattr(model_without_ddp, "get_gate_stats"):
            gate_stats = model_without_ddp.get_gate_stats(reset=True)
            if len(gate_stats) > 0:
                train_stats.update({f"gate_{k}": v for k, v in gate_stats.items()})

        if args.output_dir and args.save_ckpt:
            utils.save_model(
                args=args,
                model=model,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                loss_scaler=loss_scaler,
                epoch=epoch,
                model_ema=model_ema,
            )

        test_stats = None
        if data_loader_val is not None:
            test_stats = validation_one_epoch(data_loader_val, model, device)
            print(f"Val on {len(dataset_val)} videos: {test_stats['acc1']:.2f}%")
            improved = (args.val_metric != 'loss' and best_metric < test_stats[args.val_metric]) or \
                       (args.val_metric == 'loss' and best_metric > test_stats[args.val_metric])
            if improved:
                best_metric = test_stats[args.val_metric]
                best_epoch = epoch
                if args.output_dir and args.save_ckpt:
                    utils.save_model(
                        args=args,
                        model=model,
                        model_without_ddp=model_without_ddp,
                        optimizer=optimizer,
                        loss_scaler=loss_scaler,
                        epoch=epoch,
                        model_ema=model_ema,
                        is_best=True,
                    )
            print(f"Best '{args.val_metric.upper()}': {best_metric:.4f} (epoch={best_epoch})")

        if sfer_data_loader_val is not None:
            sfer_test_stats = sfer_validation_one_epoch(sfer_data_loader_val, model, device)
            print(f"SFER val on {len(sfer_dataset_val)} images: {sfer_test_stats['sfer_acc1']:.2f}%")
            improved = (args.val_metric != 'loss' and sfer_best_metric < sfer_test_stats['sfer_acc1']) or \
                       (args.val_metric == 'loss' and sfer_best_metric > sfer_test_stats['sfer_loss'])
            if improved:
                sfer_best_metric = sfer_test_stats['sfer_acc1']
                sfer_best_epoch = epoch
                if args.output_dir and args.save_ckpt and args.mode == 'sfer':
                    utils.save_model(
                        args=args,
                        model=model,
                        model_without_ddp=model_without_ddp,
                        optimizer=optimizer,
                        loss_scaler=loss_scaler,
                        epoch=epoch,
                        model_ema=model_ema,
                        is_best=True,
                    )
            print(f"Best SFER: {sfer_best_metric:.4f} (epoch={sfer_best_epoch})")

        # Logging stats
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch, 'n_parameters': n_parameters}
        if test_stats is not None:
            log_stats.update({f'val_{k}': v for k, v in test_stats.items()})
        if sfer_data_loader_val is not None:
            log_stats.update({f'sfer_val_{k}': v for k, v in sfer_test_stats.items()})

        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

        remain_time = (time.time() - start_time) / (epoch - args.start_epoch + 1) * (args.epochs - epoch)
        print('Training remain time {}'.format(str(datetime.timedelta(seconds=int(remain_time)))))

    # Final test (last epoch)
    if data_loader_test is not None:
        preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
        _ = final_test(data_loader_test, model, device, preds_file, save_feature=args.save_feature)
        torch.distributed.barrier()

        if global_rank == 0:
            print("Start merging results...")
            # me: original merge
            final_top1, final_top5, pred_dict = merge(
                args.output_dir, num_tasks, args)
            print(
                f"Accuracy of the network on the {len(dataset_test)} test videos using last epoch model: Top-1: {final_top1:.2f}%, Top-5: {final_top5:.2f}%")
            log_stats = {'Final Top-1 (last epoch)': final_top1,
                        'Final Top-5 (last epoch)': final_top5}
            # me: more metrics
            from sklearn.metrics import confusion_matrix, f1_score
            preds, labels = pred_dict['pred'], pred_dict['label']
            print(f'Total test samples: {len(preds)}')
            conf_mat = confusion_matrix(y_pred=preds, y_true=labels)
            print(f'Confusion Matrix:\n{conf_mat}')
            class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
            print(f"Class Accuracies: {[f'{i:.2%}' for i in class_acc]}")
            uar = np.mean(class_acc)
            war = conf_mat.trace() / conf_mat.sum()
            print(f'UAR: {uar:.2%}, WAR: {war:.2%}')
            weighted_f1 = f1_score(y_pred=preds, y_true=labels, average='weighted')
            micro_f1 = f1_score(y_pred=preds, y_true=labels, average='micro')
            macro_f1 = f1_score(y_pred=preds, y_true=labels, average='macro')
            print(
                f'Weighted F1: {weighted_f1:.4f}, micro F1: {micro_f1:.4f}, macro F1: {macro_f1:.4f}')

            if args.output_dir and utils.is_main_process():
                with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    # last
                    f.write(f"Evaluation on the test set using last epoch model:\n")
                    f.write(json.dumps(log_stats) + "\n")
                    # me: save to log.txt
                    f.write(f'Final UAR: {uar:.2%}, Final WAR: {war:.2%}\n')
                    f.write(f'Final Confusion Matrix:\n{conf_mat}\n')
                    f.write(
                        f'Final Class Accuracies: {[f"{i:.2%}" for i in class_acc]}\n')
                    f.write(
                        f'Final Weighted F1: {weighted_f1:.4f}, Final Micro F1: {micro_f1:.4f}, Final Macro F1: {macro_f1:.4f}\n')
                # me: save preds and labels
                import pandas as pd
                # last
                df = pd.DataFrame(pred_dict)
                df.to_csv(os.path.join(args.output_dir, 'pred_last.csv'), index=False)

        print('Final test on the best epoch model')
        checkpoint = torch.load(os.path.join(
            args.output_dir, 'checkpoint-best.pth'), map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])

        preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
        test_stats = final_test(data_loader_test, model,
                                device, preds_file, save_feature=args.save_feature)

        torch.distributed.barrier()

        if global_rank == 0:
            print("Start merging results...")
            # me: original merge
            final_top1, final_top5, pred_dict = merge(
                args.output_dir, num_tasks, args)
            print(
                f"Accuracy of the network on the {len(dataset_test)} test videos using best epoch model: Top-1: {final_top1:.2f}%, Top-5: {final_top5:.2f}%")
            log_stats = {'Final Top-1 (best epoch)': final_top1,
                        'Final Top-5 (best epoch)': final_top5}
            # me: more metrics
            from sklearn.metrics import confusion_matrix, f1_score
            preds, labels = pred_dict['pred'], pred_dict['label']
            print(f'Total test samples: {len(preds)}')
            conf_mat = confusion_matrix(y_pred=preds, y_true=labels)
            print(f'Confusion Matrix:\n{conf_mat}')
            class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
            print(f"Class Accuracies: {[f'{i:.2%}' for i in class_acc]}")
            uar = np.mean(class_acc)
            war = conf_mat.trace() / conf_mat.sum()
            print(f'UAR: {uar:.2%}, WAR: {war:.2%}')
            weighted_f1 = f1_score(y_pred=preds, y_true=labels, average='weighted')
            micro_f1 = f1_score(y_pred=preds, y_true=labels, average='micro')
            macro_f1 = f1_score(y_pred=preds, y_true=labels, average='macro')
            print(
                f'Weighted F1: {weighted_f1:.4f}, micro F1: {micro_f1:.4f}, macro F1: {macro_f1:.4f}')

            if args.output_dir and utils.is_main_process():
                with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    # last
                    f.write(f"Evaluation on the test set using best epoch model:\n")
                    f.write(json.dumps(log_stats) + "\n")
                    # me: save to log.txt
                    f.write(f'Final UAR: {uar:.2%}, Final WAR: {war:.2%}\n')
                    f.write(f'Final Confusion Matrix:\n{conf_mat}\n')
                    f.write(
                        f'Final Class Accuracies: {[f"{i:.2%}" for i in class_acc]}\n')
                    f.write(
                        f'Final Weighted F1: {weighted_f1:.4f}, Final Micro F1: {micro_f1:.4f}, Final Macro F1: {macro_f1:.4f}\n')
                # me: save preds and labels
                import pandas as pd
                # last
                df = pd.DataFrame(pred_dict)
                df.to_csv(os.path.join(args.output_dir, 'pred_best.csv'), index=False)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    opts, ds_init = get_args()
    print(opts.train_label_path, opts.test_label_path, opts.save_ckpt_freq)
    opts.port = random.randint(10000, 20000)
    opts.nprocs = 1 if opts.eval else torch.cuda.device_count()
    if opts.output_dir:
        Path(opts.output_dir).mkdir(parents=True, exist_ok=True)
    mp.spawn(main, nprocs=opts.nprocs, args=(opts.nprocs, opts, ds_init))
