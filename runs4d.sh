#!/bin/bash
#SBATCH --job-name=s4d_train
#SBATCH --gres=gpu:a6000:2          #request 2 RTX 6000 Ada GPU
#SBATCH --cpus-per-task=8             #number of CPU cores to use
#SBATCH --mem=96G                     #memory allocation
#SBATCH --time=60:00:00               #20 hour limit
#SBATCH --output=job-%j.out           #standard output file
#SBATCH --error=job-%j.err            #standard error file

# ---- Load environment ----
module load Miniforge3/24.11.3-1

# Activate your conda environment
source activate
conda activate s4d

# ---- Run your training script ----
cd finetune && bash run_dfew.sh

