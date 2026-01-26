#!/bin/bash
#SBATCH --export=ALL
#SBATCH -J trimer0
#SBATCH -N 1 -n 1 -t 00:00:00
#SBATCH -p allcpu --cpus-per-task=8
#SBATCH -o trimer.out

deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/trimer -F e_tot f_tot conv rdm -d results/trimer -G
