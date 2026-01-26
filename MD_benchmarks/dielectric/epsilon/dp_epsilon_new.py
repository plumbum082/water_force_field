#!usr/bin/env python3
from openmm.app import *
from openmm import *
from openmm.unit import *
import random
import numpy as np
# import mdtraj as md
import MDAnalysis as mda
from MDAnalysis.coordinates import XYZ
import mdtraj as md
import matplotlib.pyplot as plt
import jax
from jax import jit, value_and_grad, vmap, pmap, grad, vjp, tree_util, random
import jax.numpy as jnp
from jax.config import config
config.update("jax_debug_nans", True)
config.update("jax_enable_x64", True)
# from dipole import DipoleMoment
import linecache
def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()

# KB = 1.380649e-23 # J/K
KB = 8.617333262e-5 # eV/K
NA = 6.0221408e23
m_O = 15.999
m_H = 1.008
c = 299792458
T = 298.15
dc0 = 0.00552635 # e^2*eV^-1*angstrom^-1

# n_frames = 9000 #production
# tot_points = 10000
# start = tot_points - n_frames
# nve_traj = md.load("./simulation.pos_0.dcd", top="water256_298k.pdb")[start:]
# n_atoms = nve_traj.n_atoms

# positions = nve_traj.xyz * 10  #angstrom
# box = nve_traj.unitcell_vectors * 10  #angstrom

traj_filename = '../simulation.pos_0.xyz'
nve_traj = XYZ.XYZReader(traj_filename)
n_frames = 13000 #production
tot_points = 15000
start = tot_points - n_frames
n_atoms = nve_traj[0].n_atoms
positions = np.zeros((n_frames,n_atoms,3), dtype = np.float64)
box = np.zeros((n_frames,3,3), dtype = np.float64)
for i in range(start, start+n_frames):
    pos = nve_traj[i].positions
    positions[i-start] = pos
    L = float(get_line_context(traj_filename,i*(n_atoms+2)+2).split()[2])
    box[i-start] = np.array([[L,0,0],[0,L,0],[0,0,L]])

positions = jnp.array(positions) #angstrom
box = jnp.array(box)             #angstrom
# dipole = np.zeros((n_frames,3), dtype = np.float64)
# volume = np.zeros((n_frames,), dtype = np.float64)

from deepmd.infer import DeepDipole
dipole_model = DeepDipole('dipole.pb')

from cal_dipole import calculate_dipole_h2o
from spectra_flow.utils import do_pbc

def calc_dipole_h2o(pos, box, atype, wc):
    mask_O = atype == 0
    coords = do_pbc(pos, box) # type: ignore
    nframes = coords.shape[0]
    wc = wc.reshape(nframes, -1, 3)
    return calculate_dipole_h2o(
        coords[:, mask_O], coords[:, ~mask_O], box, wc, r_bond = 1.2 # type: ignore
    ).reshape(nframes, -1)

# @partial(vmap, in_axes=(0,None,None), out_axes=(0))
def make_dipole(pos, box, dipole_model):
    atype = np.tile([0, 1, 1], n_atoms//3)
    # box = np.tile(box.reshape([1, 3, 3]), (len(pos), 1, 1))
    wanniers = []
    for i in range(len(pos)//1):
        wannier = dipole_model.eval(pos[1*i:1*(i+1)], box[1*i:1*(i+1)], atype)
        wanniers.append(wannier)
    wannier = np.concatenate(wanniers)
    wannier /= 40.0
    # print(wannier.shape)
    dipole = calc_dipole_h2o(pos, box, atype, wannier)
    return dipole

dipole = make_dipole(positions, box, dipole_model)
np.save('dipole',dipole)

# dipole = np.load('dipole.npy')

# resfile = open('result_time','w')
c=KB*T*dc0
volume=np.linalg.det(box)
eps=[]
for j in range(130):
    eps.append(np.average(np.var(dipole[:(j+1)*100], axis=0))/(c*np.average(volume[:(j+1)*100])))
    # Mom = dipole[:(j+1)*500]
    # M = np.sum(Mom, axis=0)
    # M2 = np.sum(Mom*Mom, axis=0)
    # cell = box[:(j+1)*500]
    # volume = np.linalg.det(cell)
    # V_avg = np.average(volume)
    # M /= len(Mom)
    # M2 /= len(Mom)
    # fluct = M2 - M * M
    # eps = fluct / (KB*T*V_avg*dc0)
    # eps_mean = eps.mean()
    # eps += 1
    # eps_mean += 1 
    # time = 500 + (j+1)*500*0.1  #ps
    # print(time, eps_mean, file=resfile)
# resfile.close()

eps = np.array(eps) + 1
dt = 0.5 #ps
t = np.linspace(2100*dt, 15000*dt, 130)
np.savetxt('time_eps_new', np.stack([t, eps], axis=1))

