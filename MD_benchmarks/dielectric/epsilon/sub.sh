#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=eps_m0
#SBATCH -N 1 -c 1
#SBATCH -p rtx3090 --gres=gpu:1
#SBATCH -o out -e err

module load gcc/8.3.0
module load cuda/11.8
module load cudnn/8.7-cuda_11.x
# conda activate /share/home/hanbin/.conda/envs/dmff_1.0

echo "***** start time *****"
date

python dp_epsilon_new.py 

echo "***** finish time *****"
date

sleep 1
 


