#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=test
#SBATCH -N 1 -c 1
#SBATCH -p gpu --gres=gpu:1

# module load cuda/12.1
# module load cudnn/8.9.6.50_cuda12
# conda activate dmff-ipi3.0

# module load cuda/11.4

python smp_calc_avg_unit_Ts_allm.py
python make_data_bulk.py
