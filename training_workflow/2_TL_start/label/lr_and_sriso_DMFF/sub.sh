#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=dmff
#SBATCH -N 1 -c 1
#SBATCH -p rtx3090 --gres=gpu:1
#SBATCH -o out -e err

module load cuda/11.4

echo "***** start time *****"
date

python calc_dmff.py 

echo "***** finish time *****"
date
