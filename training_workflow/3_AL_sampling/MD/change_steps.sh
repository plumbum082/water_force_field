#!/bin/bash
for T in 280k 300k 320k;do
for density in 0.96 1.00 1.04;do
sed -i 's/<total_steps>400000/<total_steps>300000/g' ${T}_${density}/input.xml
done
done

for T in 280k 300k 320k;do
for density in 0.90 1.10;do
sed -i 's/<total_steps>300000/<total_steps>200000/g' ${T}_${density}/input.xml
done
done
