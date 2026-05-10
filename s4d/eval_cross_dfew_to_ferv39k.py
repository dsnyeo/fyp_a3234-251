# finetune/s4d/eval_cross_dfew_to_ferv39k.py
import os
import subprocess
from pathlib import Path
from datetime import datetime

CKPT = "/projects/dyeo022/S4D/Base/base_uf6_checkpoint.pth"
OUT  = "saved/eval/DFEW_to_FERV39K/base_uf6_demo/Last"

# Resolve repo root robustly:
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]  # -> .../S4D
RUN_PY    = REPO_ROOT / "finetune" / "s4d" / "run_class_finetuning.py"

# Check if output dir exists first
os.makedirs(OUT, exist_ok=True)

# Sync log filename with experiment folder name (base_new)
exp_name = Path(OUT).parts[-2]   # "base_new"
log_path = os.path.join(OUT, f"{exp_name}_{datetime.now():%Y%m%d_%H%M%S}.out")

cmd = [
  "python", str(RUN_PY),
  "--mode", "dfer",
  "--data_set", "FERV39k",
  "--nb_classes", "7",
  "--data_path", "finetune/data/FERV39K/2_ClipsforFaceCrop",
  "--test_label_path", "/projects/dyeo022/S4D/finetune/data/FERV39K/Annotation/test.csv",
  "--log_dir", OUT, "--output_dir", OUT,
  "--batch_size", "16",
  "--num_sample", "1",
  "--input_size", "224", "--short_side_size", "224",
  "--num_frames", "16", "--sampling_rate", "1",
  "--test_num_segment", "2", "--test_num_crop", "2",
  "--num_workers", "8",
  "--resume", CKPT,
  "--eval",

  # must match training architecture
  "--moe_type", "moe_adapters", "--num_experts", "8", "--top_k", "2", "--moe_layers", "6",
  "--clip_model_name", "openai/clip-vit-base-patch16",
  "--use_clip_preprocess",
  "--temporal_pool", "mean",
  "--freeze_clip",
  "--unfreeze_last_n", "6",
  "--gate_type", "none",
]

# Use a copy of env to avoid side effects
env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = "0"

print(f"Saving + streaming terminal log to: {log_path}")

with open(log_path, "w") as f:
    # Optional: write header into log
    f.write("Running:\n" + " ".join(cmd) + "\n\n")
    f.flush()

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    for line in proc.stdout:
        print(line, end="")   # show in terminal
        f.write(line)         # write to file

    proc.wait()

if proc.returncode != 0:
    raise RuntimeError(f"Eval failed (code {proc.returncode}). See log: {log_path}")

# After evaluation finishes, compute confusion matrix
# ------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

pred_file = os.path.join(OUT, "pred.csv")

class_names = ["Happy", "Sad", "Neutral", "Angry", "Surprise", "Disgust", "Fear"]

if not os.path.exists(pred_file):
    raise FileNotFoundError(
        f"pred.csv not found at: {pred_file}. "
        f"Make sure run_class_finetuning.py is saving it in output_dir."
    )

df = pd.read_csv(pred_file)
preds = df["pred"].to_numpy()
labels = df["label"].to_numpy()

print("Top1 from pred.csv:", (labels == preds).mean())

cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
print("Confusion Matrix (rows=true, cols=pred):\n", cm)

cm_csv = os.path.join(OUT, "frame_confusion_matrix.csv")
np.savetxt(cm_csv, cm, delimiter=",", fmt="%d")
print(f"Saved confusion matrix CSV to: {cm_csv}")

cm_norm = cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
cm_norm_csv = os.path.join(OUT, "frame_confusion_matrix_norm_row.csv")
np.savetxt(cm_norm_csv, cm_norm, delimiter=",", fmt="%.6f")
print(f"Saved normalized (row) confusion matrix CSV to: {cm_norm_csv}")

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation="nearest")
plt.title("DFEW → FERV39K Confusion Matrix (counts)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.yticks(range(len(class_names)), class_names)
plt.tight_layout()
cm_png = os.path.join(OUT, "frame_confusion_matrix.png")
plt.savefig(cm_png, dpi=200)
plt.close()
print(f"Saved confusion matrix PNG to: {cm_png}")

plt.figure(figsize=(10, 8))
plt.imshow(cm_norm, interpolation="nearest")
plt.title("DFEW → FERV39K Confusion Matrix (row-normalized)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.yticks(range(len(class_names)), class_names)
plt.tight_layout()
cm_norm_png = os.path.join(OUT, "frame_confusion_matrix_norm_row.png")
plt.savefig(cm_norm_png, dpi=200)
plt.close()
print(f"Saved normalized confusion matrix PNG to: {cm_norm_png}")