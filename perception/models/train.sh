#!/bin/bash

#SBATCH --job-name=TrainTransFuser
#SBATCH --nodes=1 --ntasks-per-node=8 --gres=gpu:a100:1
#SBATCH --time=5:00:00
#SBATCH --qos=coc-ice
#SBATCH --output=./.logs/train_log.out
#SBATCH --mail-type=NONE

cd $SLURM_SUBMIT_DIR

module load anaconda3
conda activate /storage/ice1/2/3/asheshadri33/CS-4641-Project/environment/.conda
python3 train.py