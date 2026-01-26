from torch.utils.data import DataLoader
import pickle
import numpy as np
import os
import sys

with open('data_eann.pickle', 'rb') as ifile:
    data = pickle.load(ifile)

# data['512water']['pos']=data['512water']['pos']*10
# data['512water']['box']=data['512water']['box']*10
# data['512water']['force']=data['512water']['force']*0.1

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
                data[key]['box'][i], \
                data[key]['elem'], \
                data[key]['energy'][i], \
                data[key]['force'][i]]

    def __len__(self):
        return self.n_data


# box = np.array([[50.000,  0.   ,  0.   ],
#                 [ 0.   , 50.000,  0.   ],
#                 [ 0.   ,  0.   , 50.000]])

trunk = []
for key in data:
    # dataset = MolDataSet('data_eann.pickle', key)
    dataset = MolDataSet(data, key)
    train_loader = DataLoader(dataset, shuffle=True, batch_size=1, drop_last=False) # shuffle=False
    for (pos, box, elems, e_sr, force) in train_loader:
        trunk.append([elems, pos, force, e_sr, box])

np.random.seed(0)
np.random.shuffle(trunk)

split = int(0.9*len(trunk))
train_case = trunk[0:split] # 394
test_case = trunk[split:] # 44

os.makedirs(f'./data/train/', exist_ok=True)

###### ref 
with open('./data/train/configuration', 'w') as f:
    ipt = 1
    for case in train_case:
        print('point= ', ipt, file=f)
        # print(case[1].shape,case[4].shape)
        box = case[4][0]
        print('%08f   %08f   %08f\n%08f   %08f   %08f\n%08f   %08f   %08f'%(box[0][0],0,0,0,box[1][1],0,0,0,box[2][2]), file=f)
        print('pbc 1  1  1', file=f)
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


os.makedirs(f'./data/test/', exist_ok=True)
###### ref 
with open('./data/test/configuration', 'w') as f:
    ipt = 1
    for case in test_case:
        print('point= ', ipt, file=f)
        box = case[4][0]
        print('%08f   %08f   %08f\n%08f   %08f   %08f\n%08f   %08f   %08f'%(box[0][0],0,0,0,box[1][1],0,0,0,box[2][2]), file=f)
        print('pbc 1  1  1', file=f)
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
