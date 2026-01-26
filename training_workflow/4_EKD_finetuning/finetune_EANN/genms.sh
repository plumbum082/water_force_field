#!/bin/bash
for i in 0 1 2 3 4
do
mkdir model${i}
cp -r para job.sh ./model${i}/
cp ./TLALmodels/model${i}_tl/EANN.pth ./model${i}/
done
