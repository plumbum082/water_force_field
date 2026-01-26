import pickle
import numpy as np
import mdtraj as md
import sys
import numpy as np
import MDAnalysis as mda
from MDAnalysis.coordinates import XYZ
from MDAnalysis.lib.distances import distance_array
import random
import jax
import jax.numpy as jnp
import os
from calc_ene import DMFFDriver

import linecache
def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()

# ===== Inputs =====

dirpath=sys.argv[1]
runname = dirpath.split('/')[2]

xyz_file = dirpath+'simulation.pos_0.xyz'
# xyz_reader = XYZ.XYZReader(xyz_file)
bulk_pdb=dirpath+'h2o512.pdb'
trajectory = md.load(xyz_file, top=bulk_pdb)

cell = []
fo = open(xyz_file,'r')
for line in fo.readlines():
    if line.startswith('# CELL(abcABC):'):
        words = line.split("   ")
        cell.append(np.diag(np.array([float(words[1]),float(words[2]),float(words[3])])))
cell = np.array(cell)*0.1 

# box_length = float(get_line_context(bulk_pdb,1).split()[1])
# box = np.diag(np.array([box_length, box_length, box_length]))  # orthorhombic box

n_waters = 512  # number of waters
startp = 520
endp = len(trajectory)
stepp = 20 #2ps

r_xml = 'residues.xml' # xml file that defines residues

positions=trajectory.xyz[startp:endp:stepp]
boxes=cell[startp:endp:stepp]

E_all=[]
G_all=[]

batch_size=2
for i in range(5):
    f_xml = 'm'+str(i)+'/forcefield.xml' # xml file that defines the force field
    driver_dmff = DMFFDriver(bulk_pdb, f_xml, r_xml)

    batch_ene_pred=[]
    batch_grad_pred=[]
    for i in range(0, len(positions), batch_size):
        batch_pos = positions[i:i + batch_size]
        batch_box = boxes[i:i + batch_size]
        ene, grad=driver_dmff.tot_force_vmap(batch_pos,batch_box)
        batch_ene_pred.append(ene)
        batch_grad_pred.append(grad)

    E = np.concatenate(batch_ene_pred)
    G = np.concatenate(batch_grad_pred)

    # E=[]
    # G=[]
    # for idx in range(len(positions)):
    #     ene, grad=driver_dmff.tot_force(positions[idx],boxes[idx])
    #     E.append(ene)
    #     G.append(grad)
    # E=np.array(E)
    # G=np.array(G)

    print(E.shape,G.shape)
    E_all.append(E)
    G_all.append(G)

E_all=np.array(E_all)
F_all=-np.array(G_all)

print(positions.shape,boxes.shape,E_all.shape,F_all.shape)

data = {}
xmer='512water'

data[xmer] = {'pos':positions*10, 'box':boxes*10, 'energy': E_all ,'force': F_all*0.1}

with open('tempdata/data_512water_eann_'+runname+'.pickle', 'wb') as f:
    pickle.dump(data, f)



