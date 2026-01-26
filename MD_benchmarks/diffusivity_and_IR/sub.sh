#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=m2
#SBATCH -N 1 -c 2
#SBATCH -p gpu_4090 --gres=gpu:1
#SBATCH -o out -e err

module load cuda/11.8
module load cudnn/8.6.0_cuda11.x
source activate dmff-dev

echo "***** start time *****"
date

python nvt_nve.py > log

sleep 5

python tcf_se.py > results

echo "***** finish time *****"
date

sleep 1
 
