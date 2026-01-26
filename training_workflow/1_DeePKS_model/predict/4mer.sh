#!/bin/bash
#SBATCH --export=ALL
#SBATCH -J 4mer
#SBATCH -N 1 -n 1 -t 00:00:00
#SBATCH -p Platinum9242 --cpus-per-task=32
#SBATCH -o 4mer.out

deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/4mer -F e_tot f_tot conv rdm -d results/4mer -G
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_4/gamo4_1 -F e_tot f_tot conv rdm -d results/gamo_4/gamo4_1 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_4/gamo4_2 -F e_tot f_tot conv rdm -d results/gamo_4/gamo4_2 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_4/gamo4_3 -F e_tot f_tot conv rdm -d results/gamo_4/gamo4_3 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_4/gamo4_4 -F e_tot f_tot conv rdm -d results/gamo_4/gamo4_4 -G  
