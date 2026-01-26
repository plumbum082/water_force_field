#!/bin/bash
echo start time >> log
date >> log
ln -s ../lastiter_models/params_eann_*_no_list.pickle ./
for T in 280k 300k 320k;do
for density in 0.90 0.96 1.00 1.04 1.10;do
python smp_and_pred_bulk.py ../classical_md/${T}_${density}/ >> log
done
done
python calc_local_uncertainty.py >> log
for T in 280k 300k 320k;do
for density in 0.90 0.96 1.00 1.04 1.10;do
python sample_candidate_clusters.py ${T}_${density} >> log
done
done
python combineall_candidates.py >> log
echo end time >> log
date >> log
