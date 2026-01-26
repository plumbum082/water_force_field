#!/bin/bash
for temperature in 280 300 320;do
T=${temperature}k
for density in 0.90 0.96 1.00 1.04 1.10;do
# mkdir ${T}_${density}
cp template/* ./${T}_${density}/
sed -i "s/params_eann_0_no_list/params_eann_3_no_list/g" ./${T}_${density}/forcefield.xml
sed -i "s/md_test/md_${T}_${density}/g" ./${T}_${density}/job.json
sed -i "s/units='kelvin'> 300/units='kelvin'> ${temperature}/g" ./${T}_${density}/input.xml
done
done

for T in 280k 300k 320k;do
for density in 0.90 1.10;do
sed -i 's/<total_steps>400000/<total_steps>300000/g' ${T}_${density}/input.xml
done
done
