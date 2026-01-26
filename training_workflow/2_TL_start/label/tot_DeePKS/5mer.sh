#!/bin/bash
#SBATCH --export=ALL
#SBATCH -J 5mer0
#SBATCH -N 1 -n 1 -t 00:00:00
#SBATCH -p fat --cpus-per-task=32
#SBATCH -o 5mer.out

deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/5mer -F e_tot f_tot conv rdm -d results/5mer -G
