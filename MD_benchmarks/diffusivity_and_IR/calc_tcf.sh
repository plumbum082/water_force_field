#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=m0
#SBATCH -N 1 -c 1
#SBATCH -p 4090 --gres=gpu:1
#SBATCH -o out -e err

# module load cuda/11.8
# module load cudnn/8.6.0_cuda11.x
# source activate dmff-dev

export LD_LABRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda-12.3/lib64
export PATH=$PATH:/usr/local/cuda-12.3/bin
export CUDA_HOME=$CUDA_HOME:/usr/local/cuda-12.3

echo "***** start time *****"
date

python tcf_se.py

echo "***** finish time *****"
date

sleep 1
