#!/bin/bash
for ((i=0;i<=4;i++))
do
python params_trans.py traintlcc/model${i}_tl/ ${i}
done
