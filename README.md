# CLIP-S4D: Dynamic Facial Expression Recognition

This repository contains an implementation of **CLIP-S4D**, a CLIP-enhanced variant inspired by the original **Static for Dynamic (S4D)** framework for Dynamic Facial Expression Recognition (DFER).

The project explores how a pretrained **CLIP ViT-B/16 visual encoder** can be integrated into the S4D-style training pipeline to improve transferable visual representation learning for video-based facial expression recognition.

<p align="center">
  <img width="1024" height="506" alt="CLIP-S4D overview" src="https://github.com/user-attachments/assets/db750330-84e2-4128-96c3-77c4a8fdc76c" />
</p>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Original S4D Repository](#original-s4d-repository)
- [Datasets](#datasets)
- [Pretrained Weights](#pretrained-weights)
- [Training and Fine-Tuning](#training-and-fine-tuning)
- [Cross-Dataset Evaluation](#cross-dataset-evaluation)
- [Visualization](#visualization)
- [Notes for Users](#notes-for-users)
- [Citation](#citation)

---

## Project Overview

Dynamic Facial Expression Recognition aims to classify facial emotions from video sequences by learning both:

- **Spatial features** from individual facial frames
- **Temporal features** from expression changes across frames

This repository builds on the S4D framework by introducing a CLIP-based visual backbone for experimentation. The implementation supports fine-tuning and evaluation on commonly used DFER datasets such as **DFEW** and **FERV39K**.

This project was developed and tested primarily on a GPU cluster environment using Slurm job scheduling.

---

## Original S4D Repository

This work is inspired by the official S4D implementation:

[https://github.com/MSA-LMC/S4D/tree/main](https://github.com/MSA-LMC/S4D/tree/main)

Please refer to the original repository for the baseline S4D implementation, model details, and official setup instructions.

---

## Datasets

The following datasets are used in this project:

| Dataset | Description | Access |
|---|---|---|
| AffectNet-7 / AffectNet Short | Static facial expression dataset used for pretraining or static supervision | Download using the link from Hugging Face |
| DFEW | Video-based dynamic facial expression dataset | Request access from the dataset authors |
| FERV39K | Large-scale in-the-wild dynamic facial expression dataset | Request access from the dataset authors |

Dataset links:
- AffectNet Short: [https://huggingface.co/datasets/Mauregato/affectnet_short/tree/main/data](https://huggingface.co/datasets/Mauregato/affectnet_short/tree/main/data)
- DFEW: [https://dfew-dataset.github.io/download.html](https://dfew-dataset.github.io/download.html)
- FERV39K: [https://github.com/wangyanckxx/FERV39k](https://github.com/wangyanckxx/FERV39k)

> Note: DFEW and FERV39K require permission from the dataset authors. Please follow the official dataset access instructions before using them.

---

## Pretrained Weights

Download the pretrained S4D weights from Hugging Face:

[https://huggingface.co/cyinen/S4D](https://huggingface.co/cyinen/S4D)

After downloading, place the pretrained weights in the following directory:

```bash
finetune/checkpoints/pretrain/voxceleb2+AffectNet/
```

Make sure the checkpoint path in your training or fine-tuning scripts matches the location of the downloaded weights.

---

## Training and Fine-Tuning

Fine-tuning is controlled through the shell scripts provided in the repository.

### 1. Select the target dataset

Open `runs4d.sh` and choose the dataset-specific script that you want to run:

```bash
run_dfew.sh       # Fine-tune on DFEW
run_ferv39k.sh    # Fine-tune on FERV39K
```

Update any dataset paths, checkpoint paths, output directories, and training configurations according to your local or cluster environment.

### 2. Submit the training job

For a Slurm-based GPU cluster, run:

```bash
sbatch runs4d.sh
```

### 3. Monitor training logs

After the job starts, the system will create an output directory such as:

```bash
saved/
```

Training logs can be monitored through the generated log files, such as:

```bash
nohup.out
```

The final checkpoint will usually be saved as:

```bash
checkpoint.pth
```

inside the corresponding `saved/` directory.

---

## Cross-Dataset Evaluation

After fine-tuning is completed, use the saved checkpoint for cross-dataset evaluation.

### 1. Locate the checkpoint

Find the trained checkpoint file, usually named:

```bash
checkpoint.pth
```

Copy the relative path of the checkpoint and update it inside the relevant evaluation script.

### 2. Run evaluation for CLIP-S4D

```bash
python eval_cross_dfew_to_ferv39k.py
```

### 3. Run evaluation for ViT-S4D baseline

```bash
python eval_vitmoe_cross_dfew_to_ferv39k.py
```

> Important: For ViT-S4D baseline evaluation, replace the modified `run_class_finetuning` and `engine_for_finetuning` scripts with the original versions from the official S4D repository before running the evaluation.

---

## Visualization

Visualization scripts are provided in the repository to support model interpretation and qualitative analysis.

To generate visualizations:

1. Open the relevant visualization script.
2. Update the input frame directory, checkpoint path, output directory, and configuration settings.
3. Run the script according to the instructions provided inside the file.

These scripts can be used to inspect model attention or visual behavior across selected video frames.

---

## Notes for Users

- Update all dataset paths before training or evaluation.
- Ensure that pretrained weights are placed in the correct checkpoint directory.
- Use the correct script depending on whether you are evaluating CLIP-S4D or the original ViT-S4D baseline.
- Keep separate output folders for different experiments to avoid overwriting checkpoints.
- When running on a GPU cluster, check your Slurm output and error logs regularly.
- Dataset licenses and usage restrictions must be respected.

---

## Citation

If you find this repository helpful, please consider citing the related works below.

```bibtex
@ARTICLE{10663980,
  author={Chen, Yin and Li, Jia and Shan, Shiguang and Wang, Meng and Hong, Richang},
  journal={IEEE Transactions on Affective Computing},
  title={From Static to Dynamic: Adapting Landmark-Aware Image Models for Facial Expression Recognition in Videos},
  year={2024},
  volume={},
  number={},
  pages={1-15},
  keywords={Adaptation models;Videos;Computational modeling;Feature extraction;Transformers;Task analysis;Face recognition;Dynamic facial expression recognition;emotion ambiguity;model adaptation;transfer learning},
  doi={10.1109/TAFFC.2024.3453443}
}

@ARTICLE{11207542,
  author={Chen, Yin and Li, Jia and Zhang, Yu and Hu, Zhenzhen and Shan, Shiguang and Wang, Meng and Hong, Richang},
  journal={IEEE Transactions on Affective Computing},
  title={Static for Dynamic: Towards a Deeper Understanding of Dynamic Facial Expressions Using Static Expression Data},
  year={2025},
  volume={},
  number={},
  pages={1-15},
  keywords={Videos;Adaptation models;Face recognition;Transformers;Semantics;Multitasking;Computer vision;Spatiotemporal phenomena;Correlation;Emotion recognition;Dynamic facial expression recognition;mixture of experts;self-supervised learning;vision transformer},
  doi={10.1109/TAFFC.2025.3623135}
}
```

---

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=MSA-LMC/S4D&type=Date)](https://star-history.com/#MSA-LMC/S4D&Date)
