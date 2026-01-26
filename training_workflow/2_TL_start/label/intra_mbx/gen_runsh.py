#/usr/bin/env/ python3

import numpy as np
import os
import sys
import re

import pickle
with open('../data_pos_candidate.pickle','rb') as ifile:
    data_pos=pickle.load(ifile)

data=data_pos[2]
n2=data.shape[0]
data=data_pos[3]
n3=data.shape[0]
data=data_pos[4]
n4=data.shape[0]
data=data_pos[5]
n5=data.shape[0]

fs=open('./run_2.sh','w')
fs.write("""#!/bin/bash
#SBATCH -N 1 -n 1 -p allcpu -t 24:00:00
export MBX_HOME=/share/home/qiangao/installation/MBX-master22

if [ -z "${MBX_HOME}" ]; then
  echo "MBX_HOME is not set"
  exit
fi 

export PYTHONPATH=$PYTHONPATH:${MBX_HOME}/plugins/python/mbx

#EXE_GAS=example.py
EXE_PBC=example_pbc.py

for ((i=1;i<=%d;i++));do
    for ((j=1;j<=2;j++));do
        python3 $EXE_PBC ./xyz_1/dimer_${i}_${j}.xyz dimer_${i}_${j} >> ./energy/ene2_${i}
    done
done
"""%(n2))
fs.close()

fs=open('./run_3.sh','w')
fs.write("""#!/bin/bash
#SBATCH -N 1 -n 1 -p allcpu -t 24:00:00
export MBX_HOME=/share/home/qiangao/installation/MBX-master22

if [ -z "${MBX_HOME}" ]; then
  echo "MBX_HOME is not set"
  exit
fi 

export PYTHONPATH=$PYTHONPATH:${MBX_HOME}/plugins/python/mbx

#EXE_GAS=example.py
EXE_PBC=example_pbc.py

for ((i=1;i<=%d;i++));do
    for ((j=1;j<=3;j++));do
        python3 $EXE_PBC ./xyz_1/trimer_${i}_${j}.xyz trimer_${i}_${j} >> ./energy/ene3_${i}
    done
done

"""%(n3))
fs.close()

fs=open('./run_4.sh','w')
fs.write("""#!/bin/bash
#SBATCH -N 1 -n 1 -p allcpu -t 24:00:00
export MBX_HOME=/share/home/qiangao/installation/MBX-master22

if [ -z "${MBX_HOME}" ]; then
  echo "MBX_HOME is not set"
  exit
fi 

export PYTHONPATH=$PYTHONPATH:${MBX_HOME}/plugins/python/mbx

#EXE_GAS=example.py
EXE_PBC=example_pbc.py

for ((i=1;i<=%d;i++));do
    for ((j=1;j<=4;j++));do
        python3 $EXE_PBC ./xyz_1/4mer_${i}_${j}.xyz 4mer_${i}_${j} >> ./energy/ene4_${i}
    done
done
"""%(n4))
fs.close()

fs=open('./run_5.sh','w')
fs.write("""#!/bin/bash
#SBATCH -N 1 -n 1 -p allcpu -t 24:00:00
export MBX_HOME=/share/home/qiangao/installation/MBX-master22

if [ -z "${MBX_HOME}" ]; then
  echo "MBX_HOME is not set"
  exit
fi 

export PYTHONPATH=$PYTHONPATH:${MBX_HOME}/plugins/python/mbx

#EXE_GAS=example.py
EXE_PBC=example_pbc.py

# mkdir energy force

for ((i=1;i<=%d;i++));do
    for ((j=1;j<=5;j++));do
        python3 $EXE_PBC ./xyz_1/5mer_${i}_${j}.xyz 5mer_${i}_${j} >> ./energy/ene5_${i}
    done
done
"""%(n5))
fs.close()

fs=open('./sum.sh','w')
fs.write("""#!/bin/bash
python sum.py dimer %d 2 ene2
python sum.py trimer %d 3 ene3
python sum.py 4mer %d 4 ene4
python sum.py 5mer %d 5 ene5
"""%(n2,n3,n4,n5))
fs.close()

fs=open('./combf.sh','w')
fs.write("""#!/bin/bash
python combf.py dimer %d 2 
python combf.py trimer %d 3
python combf.py 4mer %d 4
python combf.py 5mer %d 5
"""%(n2,n3,n4,n5))
fs.close()
