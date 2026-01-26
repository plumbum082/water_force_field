#!/bin/bash
#SBATCH --export=ALL
#SBATCH -J dimer0
#SBATCH -N 1 -n 1 -t 00:00:00
#SBATCH -p allcpu --cpus-per-task=8
#SBATCH -o dimer.out

deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/dimer -F e_tot f_tot conv rdm -d results/dimer -G
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_2/gamo2_1 -F e_tot f_tot conv rdm -d results/gamo_2/gamo2_1 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_2/gamo2_2 -F e_tot f_tot conv rdm -d results/gamo_2/gamo2_2 -G  

