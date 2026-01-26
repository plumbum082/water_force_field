#!/usr/bin/bash
import pickle
import numpy as np
data = {}

xmer='dimer'
n=2
energy = np.load('./esraniso_'+xmer+'_kj.npy')
force = np.load('./fsraniso_'+xmer+'.npy')
pos = np.load(xmer+'coord.npy')
elem = []
for i in range(n):
    elem.append('O')
    elem.append('H')
    elem.append('H')
data['dimer'] = {'pos':pos,'elem': elem ,'energy': energy ,'force': force}

xmer='trimer'
n=3
energy = np.load('./esraniso_'+xmer+'_kj.npy')
force = np.load('./fsraniso_'+xmer+'.npy')
pos = np.load(xmer+'coord.npy')
elem = []
for i in range(n):
    elem.append('O')
    elem.append('H')
    elem.append('H')
data['trimer'] = {'pos':pos,'elem': elem ,'energy': energy ,'force': force}

xmer='4mer'
n=4
energy = np.load('./esraniso_'+xmer+'_kj.npy')
force = np.load('./fsraniso_'+xmer+'.npy')
pos = np.load(xmer+'coord.npy')
elem = []
for i in range(n):
    elem.append('O')
    elem.append('H')
    elem.append('H')
data['tetramer'] = {'pos':pos,'elem': elem ,'energy': energy ,'force': force}

xmer='5mer'
n=5
energy = np.load('./esraniso_'+xmer+'_kj.npy')
force = np.load('./fsraniso_'+xmer+'.npy')
pos = np.load(xmer+'coord.npy')
elem = []
for i in range(n):
    elem.append('O')
    elem.append('H')
    elem.append('H')
data['pentamer'] = {'pos':pos,'elem': elem ,'energy': energy ,'force': force}


with open('data_eann_sr.pickle', 'wb') as f:
    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)



