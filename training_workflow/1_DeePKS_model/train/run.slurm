#!/bin/bash
#SBATCH --export=ALL
#SBATCH -J minicbsga
#SBATCH -N 1 -n 1 -t 00:00:00
#SBATCH -p allcpu --exclude=fat002 --cpus-per-task=1
#SBATCH -o train0.out
export PYTHONPATH=/share/home/qiangao/.conda/envs/py37/lib/python3.7/site-packages:$PYTHONPATH
nohup python -u -m deepks iterate args.yaml >> log.iter 2> err.iter &
echo $! > PID
wait
