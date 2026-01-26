import pickle
import numpy as np
import MDAnalysis as mda
import mdtraj as md
import sys
import openmm.app as app
import openmm.unit as unit
from calc_ene import DMFFDriver

with open('../data_pos_candidate.pickle','rb') as ifile:
    data_pos=pickle.load(ifile)

### test code ###
# pdb_0='pdbs/5mer_1.pdb'
# f_xml='forcefield.xml'
# r_xml='residues.xml'
# driver_dmff = DMFFDriver(pdb_0, f_xml, r_xml)
# box=np.eye(3)*50
# pdb='pdbs/5mer_1.pdb'
# pdb = app.PDBFile(pdb)
# positions = np.array(pdb.positions._value) * 10
# ene,grad = driver_dmff.grad(positions*0.1,box*0.1)
# print('ene',ene) #,'grad',grad*0.1)

# pdb='pdbs/4mer_1.pdb'
# driver_dmff = DMFFDriver(pdb, f_xml, r_xml)
# pdb = app.PDBFile(pdb)
# positions = np.array(pdb.positions._value) * 10
# ene,grad = driver_dmff.grad(positions*0.1,box*0.1)
# print('ene',ene)

# pdb='pdbs/trimer_1.pdb'
# driver_dmff = DMFFDriver(pdb, f_xml, r_xml)
# pdb = app.PDBFile(pdb)
# positions = np.array(pdb.positions._value) * 10
# ene,grad = driver_dmff.grad(positions*0.1,box*0.1)
# print('ene',ene)

# pdb='pdbs/dimer_1.pdb'
# driver_dmff = DMFFDriver(pdb, f_xml, r_xml)
# pdb = app.PDBFile(pdb)
# positions = np.array(pdb.positions._value) * 10
# ene,grad = driver_dmff.grad(positions*0.1,box*0.1)
# print('ene',ene)
#################


pdbs=['pdbs/dimer_1.pdb','pdbs/trimer_1.pdb','pdbs/4mer_1.pdb','pdbs/5mer_1.pdb']
r_xml='residues.xml'
f_xml='forcefield.xml'
data = {}
xmers=['dimer','trimer','tetramer','pentamer']
box=np.eye(3)*50

for nmer in list(data_pos.keys()):

    pdb=pdbs[nmer-2]
    positions = data_pos[nmer]
    print(nmer,pdb,'pos',positions.shape)

    # f_xml = 'm'+str(i)+'/forcefield_'+str(nmer)+'.xml' # xml file that defines the force field
    driver_dmff = DMFFDriver(pdb, f_xml, r_xml)

    E=[]
    G=[]
    for idx in range(len(positions)):
        ene, grad=driver_dmff.grad(positions[idx]*0.1,box*0.1)
        E.append(ene)
        G.append(grad)
    E=np.array(E)
    F=-np.array(G)

    xmer=xmers[nmer-2]
    print(xmer,'saved.')
    n=nmer
    elem = []
    for i in range(n):
        elem.append('O')
        elem.append('H')
        elem.append('H')
    data[xmer] = {'pos':positions, 'elem': elem, 'energy': E,'force': F*0.1}

with open('data_dmff_ef_kj.pickle', 'wb') as f:
    pickle.dump(data, f)

