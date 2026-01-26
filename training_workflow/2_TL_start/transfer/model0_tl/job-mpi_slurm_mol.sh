#!/bin/bash
#SBATCH -N 1 -n 1 --gres=gpu:1
#SBATCH -t 48:00:00 -o out -e err
#SBATCH -p rtx3090
#SBATCH --job-name=EANN

module load cuda/11.4
# source /share/home/bjiangch/group-zyl/.bash_profile
# conda environment
source /share/apps/Anaconda/anaconda3/etc/profile.d/conda.sh
#conda_env=dmff_0.2.0
conda_env=bohrium
export OMP_NUM_THREADS=16
#path to save the code
#path="/share/home/junmin/group/project_cocco/ml_modification/train/EANN/program/"
path="/share/home/qiangao/installation/EANN_torch_fix_lr/program/"

#Number of processes per node to launch
NPROC_PER_NODE=1

#Number of process in all modes
#WORLD_SIZE=`expr $PBS_NUM_NODES \* $NPROC_PER_NODE`

#MASTER=`/bin/hostname -s`

#MPORT=`ss -tan | awk '{print $5}' | cut -d':' -f2 | \
#        grep "[2-9][0-9]\{3,3\}" | sort | uniq | shuf -n 1`

#You will want to replace this
COMMAND="$path "
conda activate $conda_env
# python3 $COMMAND
# cd $PBS_O_WORKDIR 
#python3 -m torch.distributed.run --nproc_per_node=$NPROC_PER_NODE --max_restarts=0 --nnodes=$PBS_NUM_NODES --rdzv_id=$PBS_JOBID --rdzv_backend=c10d --rdzv_endpoint=$MASTER:$MPORT $COMMAND > out
# python3 -m torch.distributed.run --nproc_per_node=$NPROC_PER_NODE --max_restarts=0 --nnodes=1 --standalone $COMMAND > out

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$((20000 + (SLURM_JOB_ID % 30000)))
# Create a unique rendezvous id per job
export RDZV_ID="job_${SLURM_JOB_ID}_$$"

# Use the C10D backend explicitly and point rdzv_endpoint to this job's MASTER_ADDR:MASTER_PORT
python3 -m torch.distributed.run  --nproc_per_node=1 --nnodes=1  --rdzv_backend=c10d  --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT}  --rdzv_id=${RDZV_ID}  --max_restarts=0 $COMMAND > out 

# python3 -m torch.distributed.run --nproc_per_node=$NPROC_PER_NODE --max_restarts=0 --nnodes=1 --standalone $COMMAND > out

# python3 -m torch.distributed.run --nproc_per_node=1 --max_restarts=0 --nnodes=1 --standalone /share/home/junmin/group/DMFF/examples/eann/REANN/reann
