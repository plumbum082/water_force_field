#!/usr/bin/env python3
import numpy as np
import sys

import pickle
with open('../../dmff/data_dmff_ef_kj.pickle','rb') as ifile:
    data_dmff=pickle.load(ifile)


key_names=['dimer', 'trimer', 'tetramer', 'pentamer']
xmers=['dimer', 'trimer', '4mer', '5mer']
for n in [2,3,4,5]:
    xmer=xmers[n-2]
    key_name=key_names[n-2]
    
    cbs=np.loadtxt('../cbs_'+xmer,dtype=np.float64)*2625.5
    dmff=data_dmff[key_name]['energy'] #np.loadtxt(pathdir+'dmff/edmff_'+xmer+'_kj',dtype=np.float64)
    eaniso=cbs-dmff
    np.save('./bk/eanisocbs_'+xmer+'_kj.npy',eaniso)
    print(eaniso.shape,eaniso[0])



