#!/bin/bash
#SBATCH --export=ALL
#SBATCH -J trimer
#SBATCH -N 1 -n 1 -t 00:00:00
#SBATCH -p allcpu --cpus-per-task=8
#SBATCH -o trimer.out

deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/trimer -F e_tot f_tot conv rdm -d results/trimer -G
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_3/gamo3_1 -F e_tot f_tot conv rdm -d results/gamo_3/gamo3_1 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_3/gamo3_2 -F e_tot f_tot conv rdm -d results/gamo_3/gamo3_2 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_3/gamo3_3 -F e_tot f_tot conv rdm -d results/gamo_3/gamo3_3 -G  
