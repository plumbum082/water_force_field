#!/bin/bash
#SBATCH --export=ALL
#SBATCH -J 5mer
#SBATCH -N 1 -n 1 -t 00:00:00
#SBATCH -p Platinum9242 --cpus-per-task=32
#SBATCH -o 5mer.out

deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/5mer -F e_tot f_tot conv rdm -d results/5mer -G
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_5/gamo5_1 -F e_tot f_tot conv rdm -d results/gamo_5/gamo5_1 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_5/gamo5_2 -F e_tot f_tot conv rdm -d results/gamo_5/gamo5_2 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_5/gamo5_3 -F e_tot f_tot conv rdm -d results/gamo_5/gamo5_3 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_5/gamo5_4 -F e_tot f_tot conv rdm -d results/gamo_5/gamo5_4 -G  
# deepks scf scf_input.yaml -m ~/DeePKS/wtmd_dev/mini_wtmd_cbs_ga_dz/iter.15/01.train/model.pth -s systems/gamo_5/gamo5_5 -F e_tot f_tot conv rdm -d results/gamo_5/gamo5_5 -G  
