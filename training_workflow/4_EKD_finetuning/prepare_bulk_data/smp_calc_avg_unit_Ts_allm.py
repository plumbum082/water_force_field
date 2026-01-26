import pickle
import numpy as np
import MDAnalysis as mda
import mdtraj as md
import sys
from calc_ene import DMFFDriver


positions=[]
boxes=[]
for T in ['277k','298k','318k']:
    dirpath='../npt/'
    for modname in ['model0','model1','model2','model3','model4']:
        xyz_file = dirpath+T+'/'+modname+'/simulation.pos_0.xyz'
        bulk_pdb='512h2o_277cmd.pdb'
        trajectory = md.load(xyz_file, top=bulk_pdb)
        cell = []
        fo = open(xyz_file,'r')
        for line in fo.readlines():
            if line.startswith('# CELL(abcABC):'):
                words = line.split("   ")
                cell.append(np.diag(np.array([float(words[1]),float(words[2]),float(words[3])])))
        cell = np.array(cell)*0.1 
        pos=trajectory.xyz[300:500:20]  # 300ps-500ps step 20ps; each T 10 * 5
        box=cell[300:500:20]
        positions.append(pos)
        boxes.append(box)
    
    dirpath='../nvt/'
    for modname in ['model0','model1','model2','model3','model4']:
        xyz_file = dirpath+T+'/'+modname+'/simulation.pos_0.xyz'
        bulk_pdb='512h2o_277cmd.pdb'
        trajectory = md.load(xyz_file, top=bulk_pdb)
        cell = []
        fo = open(xyz_file,'r')
        for line in fo.readlines():
            if line.startswith('# CELL(abcABC):'):
                words = line.split("   ")
                cell.append(np.diag(np.array([float(words[1]),float(words[2]),float(words[3])])))
        cell = np.array(cell)*0.1 
        pos=trajectory.xyz[100:300:20]  # 100ps-300ps step 20ps; each T 10 * 5
        box=cell[100:300:20]
        positions.append(pos)
        boxes.append(box)


positions=np.concatenate(positions, axis=0)
boxes=np.concatenate(boxes, axis=0)
print(positions.shape,boxes.shape)

r_xml = 'residues.xml' # xml file that defines residues

E_all=[]
G_all=[]

batch_size=2
for j in range(5):
    f_xml = 'm'+str(j)+'/forcefield.xml' # xml file that defines the force field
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
G_all=np.array(G_all)

E_avg=np.average(E_all,axis=0)
G_avg=np.average(G_all,axis=0)
F_avg=-G_avg
print(E_avg.shape,F_avg.shape)

data = {}
xmer='512water'
n=512
elem = []
for i in range(n):
    elem.append('O')
    elem.append('H')
    elem.append('H')
data[xmer] = {'pos':positions*10,'box':boxes*10,'elem': elem ,'energy': E_avg ,'force': F_avg*0.1}

with open('data_eann.pickle', 'wb') as f:
    pickle.dump(data, f)


