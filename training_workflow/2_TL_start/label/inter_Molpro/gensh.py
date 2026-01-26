#/usr/bin/env/ python3

import numpy as np
import os
import sys
import re

import pickle
with open('data_pos_candidate.pickle','rb') as ifile:
    data_pos=pickle.load(ifile)

data=data_pos[2]
n2=data.shape[0]
data=data_pos[3]
n3=data.shape[0]
data=data_pos[4]
n4=data.shape[0]
data=data_pos[5]
n5=data.shape[0]

fs=open('./ecbs.sh','w')
fs.write("""#!/bin/bash
python ecbs.py dimer %d   
python ecbs.py trimer %d
python ecbs.py 4mer %d
python ecbs.py 5mer %d
"""%(n2,n3,n4,n5))
fs.close()

fs=open('./grep_e.sh','w')
fs.write("""#!/bin/bash
for ((i=1;i<=%d;i++)); do
    grep "E_INT(1)" ccsdt_avdz/dimer_${i}/input.out | awk '{print $4}' >> dimer_intccd #filename
    grep "E_INT" mp2_avdz/dimer_${i}/input.out | awk '{print $4}' >> dimer_intmpd #filename
    grep "E_INT" mp2_avtz/dimer_${i}/input.out | awk '{print $4}' >> dimer_intmpt #filename
done

for ((i=1;i<=%d;i++)); do
    grep "E_INT(1)" ccsdt_avdz/trimer_${i}/input.out | awk '{print $4}' >> trimer_intccd #filename
    grep "E_INT" mp2_avdz/trimer_${i}/input.out | awk '{print $4}' >> trimer_intmpd #filename
    grep "E_INT" mp2_avtz/trimer_${i}/input.out | awk '{print $4}' >> trimer_intmpt #filename
done

for ((i=1;i<=%d;i++)); do
    grep "E_INT(1)" ccsdt_avdz/4mer_${i}/input.out | awk '{print $4}' >> 4mer_intccd #filename
    grep "E_INT" mp2_avdz/4mer_${i}/input.out | awk '{print $4}' >> 4mer_intmpd #filename
    grep "E_INT" mp2_avtz/4mer_${i}/input.out | awk '{print $4}' >> 4mer_intmpt #filename
done

for ((i=1;i<=%d;i++)); do
    grep "E_INT(1)" ccsdt_avdz/5mer_${i}/input.out | awk '{print $4}' >> 5mer_intccd #filename
    grep "E_INT" mp2_avdz/5mer_${i}/input.out | awk '{print $4}' >> 5mer_intmpd #filename
    grep "E_INT" mp2_avtz/5mer_${i}/input.out | awk '{print $4}' >> 5mer_intmpt #filename
done
"""%(n2,n3,n4,n5))
fs.close()


