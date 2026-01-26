#!/usr/bin/env python
import sys
import numpy as np
import pickle
# use pytorch data loader
from torch.utils.data import DataLoader

with open('data_eann_sr_iterx_and_init.pickle', 'rb') as ifile:
    data_trn = pickle.load(ifile)

with open('test_octamer.pickle', 'rb') as ifile:
    data_tst = pickle.load(ifile)

# elements_all = ['H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca']
elements_all = ['H', 'O']
atomic_numbers = {}
for i, e in enumerate(elements_all):
    atomic_numbers[e] = i+1

mass = {
    'H': 1.00794,
    'C': 12.0107,
    'O': 15.9994,
}

class MolDataSet():
    
    # def __init__(self, pickle_fn, key):
    def __init__(self, data, key):
        # self.file = pickle_fn
        # with open(pickle_fn, 'rb') as f:
        #     data = pickle.load(f)
        self.data = data
        self.n_data = len(data[key]['pos'])
        # self.pickle = pickle_fn
        return

    def __getitem__(self, i):
        data = self.data
        return [data[key]['pos'][i], \
                data[key]['elem'], \
                data[key]['energy'][i], \
                data[key]['force'][i]]

    def __len__(self):
        return self.n_data


box = np.array([[50.000,  0.   ,  0.   ],
                [ 0.   , 50.000,  0.   ],
                [ 0.   ,  0.   , 50.000]])

train_case = []
for key in data_trn:
    # dataset = MolDataSet('data_eann_sr_iter0.pickle', key)
    dataset = MolDataSet(data_trn, key)
    train_loader = DataLoader(dataset, shuffle=True, batch_size=1, drop_last=False) # shuffle=False
    for (pos, elems, e_sr, force) in train_loader:
        train_case.append([elems, pos, force, e_sr])

###### ref 
with open('./data/train/configuration', 'w') as f:
    ipt = 1
    for case in train_case:
        print('point= ', ipt, file=f)
        print('%08f   %08f   %08f\n%08f   %08f   %08f\n%08f   %08f   %08f'%(box[0][0],0,0,0,box[1][1],0,0,0,box[2][2]), file=f)
        print('pbc 0  0  0', file=f)
        elems = case[0]
        position = case[1][0]
        forces = case[2][0]
        ene_ref = case[3]
        n_atoms = len(elems)
        for i in range(n_atoms):
            i_elem = elems[i]
            element = list(i_elem[0])[0]
            pos = position[i]
            force = forces[i]
            print(element, mass[element], '%8f  %8f  %8f  %8f  %8f  %8f'%(pos[0], pos[1], pos[2], force[0], force[1], force[2]), file=f)
        print('abprop: %8f'%ene_ref, file=f)
        ipt += 1


box = np.array([[80.000,  0.   ,  0.   ],
                [ 0.   , 80.000,  0.   ],
                [ 0.   ,  0.   , 80.000]])

test_case = []
for key in data_tst:
    dataset = MolDataSet(data_tst, key)
    train_loader = DataLoader(dataset, shuffle=True, batch_size=1, drop_last=False) # shuffle=False
    for (pos, elems, e_sr, force) in train_loader:
        test_case.append([elems, pos, force, e_sr])


###### ref 
with open('./data/test/configuration', 'w') as f:
    ipt = 1
    for case in test_case:
        print('point= ', ipt, file=f)
        print('%08f   %08f   %08f\n%08f   %08f   %08f\n%08f   %08f   %08f'%(box[0][0],0,0,0,box[1][1],0,0,0,box[2][2]), file=f)
        print('pbc 0  0  0', file=f)
        elems = case[0]
        position = case[1][0]
        forces = case[2][0]
        ene_ref = case[3]
        n_atoms = len(elems)
        for i in range(n_atoms):
            i_elem = elems[i]
            element = list(i_elem[0])[0]
            pos = position[i]
            force = forces[i]
            print(element, mass[element], '%8f  %8f  %8f  %8f  %8f  %8f'%(pos[0], pos[1], pos[2], force[0], force[1], force[2]), file=f)
        print('abprop: %8f'%ene_ref, file=f)
        ipt += 1

