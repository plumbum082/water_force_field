#!/usr/bin/env python3
import numpy as np
import sys
e0=-76.36904699*2625.5
pathdir='../../'

import pickle
with open('../../dmff/data_dmff_ef_kj.pickle','rb') as ifile:
    data_dmff=pickle.load(ifile)

key_names=['dimer', 'trimer', 'tetramer', 'pentamer']
xmers=['dimer', 'trimer', '4mer', '5mer']
for n in [2,3,4,5]:
    xmer=xmers[n-2]
    key_name=key_names[n-2]
    edmff=data_dmff[key_name]['energy'] #np.loadtxt(pathdir+'dmff/edmff_'+xmer+'_kj',dtype=np.float64)/2625.5
    edpks=np.load(pathdir+'deepks/results/'+xmer+'/e_tot.npy')[:,0]*2625.5
    eintra=np.loadtxt(pathdir+'mbx/eintra_'+xmer+'_kcal',dtype=np.float64)/627.50956*2625.5
    eanisonew=(edpks-edmff-eintra-n*e0)
    np.save('bk/esraniso_'+xmer+'_kj.npy',eanisonew)
    fdmff=data_dmff[key_name]['force'] #np.load(pathdir+'dmff/fdmff_'+xmer+'.npy')/2625.5
    fdpks=np.load(pathdir+'deepks/results/'+xmer+'/f_tot.npy')*2625.5
    fintra=np.load(pathdir+'mbx/fintra_'+xmer+'.npy')/627.50956*2625.5
    fanisonew=(fdpks-fdmff-fintra)
    np.save('bk/fsraniso_'+xmer+'.npy',fanisonew)
    print(eanisonew.shape,fanisonew.shape)

