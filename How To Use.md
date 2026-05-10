Im using the EEE GPU Cluster for this entire project

# Load Datasets
Affect-Net (Short) is loaded inside already.
DFEW and FERV39K have to obtain access from the authors via email
Links:
DFEW: https://dfew-dataset.github.io/download.html
FERV39K: https://github.com/wangyanckxx/FERV39k

# Fine-Tuning Process
In runs4d.sh, adjust which dataset u want to finetune on by changing to run_dfew.sh or run_ferv39k.sh
After that, sbatch runs4d.sh
System will create an output folder called "saved" and you can track the logs by clicking the nohup.out

# Cross Evaluation Process
Once the fine-tuning process is completed, there will be a checkpoint.pth saved inside the saved folder.
Save the checkpoint in your local drive (Optional)
Right click on the checkpoint and click copy relative path

For CLIP S4D, run python eval_cross_dfew_to_ferv39k.py

For VIT S4D, run python eval_vitmoe_cross_dfew_to_ferv39k.py
Note: You have to replace the original ViT scripts (run_class_finetuning) and (engine_for_finetuning) inside first with the original ones from the S4D github

# Visualization
Use the scripts inside the folder
Follow the instructions given.


# Enjoy exploring and enhancing!
