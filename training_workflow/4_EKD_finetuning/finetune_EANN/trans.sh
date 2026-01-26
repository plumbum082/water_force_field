#!/bin/bash
for ((i=0;i<=4;i++))
do
python params_trans.py model${i}/ ${i}
done
