#!/usr/bin/env python3
import argparse
import os
import subprocess
from pathlib import Path
from datetime import datetime


def parse_args():
    p = argparse.ArgumentParser("Cross-eval: DFEW ckpt -> FERV39K (Original ViT-MoE)")

    # Required
    p.add_argument("--ckpt", type=str, required=True, help="DFEW checkpoint path (e.g., checkpoint-best.pth)")
    p.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES (e.g., 0 or 0,1)")

    # Model (your original setup)
    p.add_argument("--model", type=str, default="vitmoe_base_patch16_160")
    p.add_argument("--nb_classes", type=int, default=7)

    # FERV39K paths (defaults based on your repo usage)
    p.add_argument("--data_set", type=str, default="FERV39k")
    p.add_argument("--data_path", type=str, default="finetune/data/FERV39K/2_ClipsforFaceCrop")
    p.add_argument("--train_label_path", type=str, default="finetune/data/FERV39K/Annotation/train.csv")
    p.add_argument("--test_label_path", type=str, default="finetune/data/FERV39K/Annotation/test.csv")

    # Eval settings
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--sampling_rate", type=int, default=1)
    p.add_argument("--input_size", type=int, default=160)
    p.add_argument("--short_side_size", type=int, default=160)
    p.add_argument("--test_num_segment", type=int, default=2)
    p.add_argument("--test_num_crop", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=8)

    # MoE (KEEP, since you trained with MoE)
    p.add_argument("--moe_type", type=str, default="moe_adapters",
                   choices=["sparse_moae", "moe_lora", "moe_adapters", "moe_adapters2",
                            "MTL", "sparse", "sparse_with_capacity", "simple"])
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--moe_layers", type=int, default=6,
                   help="NOTE: your original script converts this to layers=range(moe_layers, 12).")
    p.add_argument("--capacity_factor", type=float, default=1.0)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--aux_loss_coeff", type=float, default=1e-3)

    # Output
    p.add_argument("--output_dir", type=str, default="",
                   help="If empty, auto-create under ./saved/model/cross_eval/")
    p.add_argument("--log_file", type=str, default="cross_eval.out")

    # Point to your original runner
    p.add_argument("--run_script", type=str, default=None,
                   help="Path to run_class_finetuning.py. If None, auto-resolve relative to this file.")

    return p.parse_args()


def main():
    args = parse_args()

    ckpt = Path(args.ckpt).expanduser().resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    # Resolve run_class_finetuning_original.py
    if args.run_script is not None:
        run_py = Path(args.run_script).expanduser().resolve()
    else:
        # assume this script is placed somewhere inside your repo
        # and run_class_finetuning_original.py is alongside it or in a known location
        # You can also hardcode if you prefer.
        run_py = Path("run_class_finetuning.py").resolve()

    if not run_py.exists():
        raise FileNotFoundError(
            f"Could not find run script: {run_py}\n"
            f"Provide --run_script /absolute/path/to/run_class_finetuning.py"
        )

    # Output dir
    if args.output_dir:
        out_dir = Path(args.output_dir).expanduser().resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = (
            f"DFEWtoFERV39K_{args.model}_"
            f"{args.moe_type}_E{args.num_experts}_K{args.top_k}_moeStart{args.moe_layers}_"
            f"sr{args.sampling_rate}_bs{args.batch_size}_{ts}"
        )
        out_dir = Path("./saved/original_cross_eval/dfew_to_ferv39k") / tag
        out_dir = out_dir.resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / args.log_file

    # Build command for ORIGINAL ViT runner
    cmd = [
        "python", str(run_py),

        "--mode", "dfer",
        "--eval",
        "--dist_eval",

        "--model", args.model,
        "--data_set", args.data_set,
        "--nb_classes", str(args.nb_classes),

        "--data_path", args.data_path,
        "--train_label_path", args.train_label_path,
        "--test_label_path", args.test_label_path,

        "--resume", str(ckpt),

        "--batch_size", str(args.batch_size),
        "--num_sample", "1",
        "--input_size", str(args.input_size),
        "--short_side_size", str(args.short_side_size),
        "--num_frames", str(args.num_frames),
        "--sampling_rate", str(args.sampling_rate),
        "--test_num_segment", str(args.test_num_segment),
        "--test_num_crop", str(args.test_num_crop),
        "--num_workers", str(args.num_workers),

        "--output_dir", str(out_dir),
        "--log_dir", str(out_dir),

        # MoE args (required)
        "--moe_type", str(args.moe_type),
        "--num_experts", str(args.num_experts),
        "--top_k", str(args.top_k),
        "--moe_layers", str(args.moe_layers),
        "--capacity_factor", str(args.capacity_factor),
        "--lora_rank", str(args.lora_rank),
        "--lora_alpha", str(args.lora_alpha),
        "--aux_loss_coeff", str(args.aux_loss_coeff),
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("============================================================")
    print("Cross-eval (Original ViT-MoE): DFEW checkpoint -> FERV39K")
    print(f"GPU:       {args.gpu}")
    print(f"Model:     {args.model}")
    print(f"CKPT:      {ckpt}")
    print(f"Out dir:   {out_dir}")
    print(f"Run file:  {run_py}")
    print("Command:")
    print("  " + " ".join(cmd))
    print("============================================================")

    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)

    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed (code {proc.returncode}). See log: {log_path}")

    # Your original run script writes pred.csv inside output_dir at the end of eval (rank 0). :contentReference[oaicite:2]{index=2}
    pred_csv = out_dir / "pred.csv"
    if pred_csv.exists():
        print(f"Done. pred.csv saved at: {pred_csv}")
    else:
        print(f"Done. (pred.csv not found — check log) Log: {log_path}")


if __name__ == "__main__":
    main()