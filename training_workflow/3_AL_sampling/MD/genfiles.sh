#!/bin/bash

lastpath=../../iter0/classical_md

for T in 280k 300k 320k;do
for density in 0.90 0.96 1.00 1.04 1.10;do
cp -r ../../common/classical_md/${T}_${density} ./
cp ../lastiter_models/params_eann_4_no_list.pickle ./${T}_${density}
tail -n 1538 $lastpath/${T}_${density}/simulation.pos_0.xyz > laststruct.xyz
python xyz2pdb.py > ./${T}_${density}/h2o512.pdb
cd ${T}_${density}
sed -i "s/params_eann_3_no_list/params_eann_4_no_list/g" forcefield.xml
python make_init_pdb.py h2o512.pdb > h2o512_init.pdb
# lbg job submit -i job.json -p ./ -r ./
cd ..
done
done
rm laststruct.xyz


