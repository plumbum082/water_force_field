#!/bin/bash
#SBATCH -N 1 -n 1 
#SBATCH -t 48:00:00 -o out -e err
#SBATCH -p gpu_4090 --gpus=1
#SBATCH --job-name=EANN

# module load anaconda/2020.11
source activate py39

export OMP_NUM_THREADS=16
# path to save the code
path="/HOME/scw6851/run/qiangao/EANN_torch_fix_bc/program/"

#Number of processes per node to launch
NPROC_PER_NODE=1

# MASTER=`/bin/hostname -s`

# MPORT=`ss -tan | awk '{print $5}' | cut -d':' -f2 | \
#         grep "[2-9][0-9]\{3,3\}" | sort | uniq | shuf -n 1`


#You will want to replace this
COMMAND="$path "
# python3 -m torch.distributed.run --nproc_per_node=$NPROC_PER_NODE --max_restarts=0 --nnodes=1 --standalone --rdzv_backend=c10d --rdzv_endpoint=$MASTER:$MPORT $COMMAND > out

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$((20000 + (SLURM_JOB_ID % 30000)))
# Create a unique rendezvous id per job
export RDZV_ID="job_${SLURM_JOB_ID}_$$"

# Use the C10D backend explicitly and point rdzv_endpoint to this job's MASTER_ADDR:MASTER_PORT
python3 -m torch.distributed.run  --nproc_per_node=1 --nnodes=1  --rdzv_backend=c10d  --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT}  --rdzv_id=${RDZV_ID}  --max_restarts=0 $COMMAND > out
