#!/bin/bash
#SBATCH --export=ALL
#SBATCH --job-name=nvt
#SBATCH -N 1 -c 2
#SBATCH -p 4090 --gres=gpu:1
#SBATCH -o out -e err

export LD_LABRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda-12.3/lib64
export PATH=$PATH:/usr/local/cuda-12.3/bin
export CUDA_HOME=$CUDA_HOME:/usr/local/cuda-12.3

export OPENMM_CPU_THREADS=1
export OMP_NUM_THREADS=1

scrdir=/tmp

# clean folder
rm $scrdir/ipi_unix_dmff_*
# rm $scrdir/ipi_unix_eann_*
echo "***** start time *****"
date

# cd  $SLURM_SUBMIT_DIR
# run server
bash run_server.sh &
sleep 30

# check socket
ls -l $scrdir

# run client
# iclient=1
# while [ $iclient -le 4 ];do
#     bash run_EANN.sh &
#     export CUDA_VISIBLE_DEVICES=$((iclient+3))
#     bash run_client_dmff.sh &
#     iclient=$((iclient+1))
#     sleep 1s
# done
bash run_client_dmff.sh & 
wait

echo "***** finish time *****"
date

sleep 1
 


