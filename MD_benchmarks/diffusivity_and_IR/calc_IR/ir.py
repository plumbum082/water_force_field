import numpy as np
import jax
import jax.numpy as jnp
from jax import jit, value_and_grad, vmap, pmap, grad, vjp, tree_util, random, custom_jvp
from functools import partial
from utils import calculate_corr_vdipole, calculate_ir
from openmm.app import *
from openmm import *
from openmm.unit import *
import numpy as np
import MDAnalysis as mda
from MDAnalysis.coordinates import XYZ
import os

n_trajs = np.load('n_trajs.npy')*10
print(n_trajs.shape)

init_stru = 'water256_298k.pdb'
pdb = PDBFile(init_stru)
box = np.array(pdb.topology.getPeriodicBoxVectors()._value) * 10
natoms = len(np.array(pdb.getPositions()._value))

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
    atype = np.tile([0, 1, 1], natoms//3)
    box = np.tile(box.reshape([1, 3, 3]), (len(pos), 1, 1))
    wanniers = []
    for i in range(len(pos)//1):
        wannier = dipole_model.eval(pos[1*i:1*(i+1)], box[1*i:1*(i+1)], atype)
        wanniers.append(wannier)
    wannier = np.concatenate(wanniers)
    wannier /= 40.0
    # print(wannier.shape)
    dipole = calc_dipole_h2o(pos, box, atype, wannier)
    return dipole

def f_nout(n_trajs):
    dipoles=[]
    for i in range(len(n_trajs)):
        print(i,'s')
        # dipoles.append(make_dipole(n_trajs[i][:8000], box, dipole_model))
        dipoles.append(make_dipole(n_trajs[i], box, dipole_model))
        print(i,'e')
    return jnp.array(dipoles)

dipoles = f_nout(n_trajs)
np.save('dipoles',dipoles)
# dipoles = np.load('dipoles.npy')#[:,:,0]
print(dipoles.shape)

dt= 0.0005
corr_length = 4000
T= 298.15
nsteps= 40000
width= 800
corr = vmap(calculate_corr_vdipole, in_axes=(0, None, None))(dipoles, dt, corr_length)
corr = jnp.average(corr, axis=0)
wavenum, lineshape = calculate_ir(corr, width, dt, T, nsteps)

with open('lineshape', 'w') as file:
    for wave, shape in zip(wavenum, lineshape):
        file.write(f"{wave} {shape}\n")
t = jnp.arange(0, len(corr))*dt
with open('corr', 'w') as file:
    for t_, corr_ in zip(t, corr):
        file.write(f"{t_} {corr_}\n")
#
import matplotlib.pyplot as plt
import matplotlib.animation as ani
fig, ax = plt.subplots(figsize=(7,5))
exp_spec = np.loadtxt('exp_IR_water')
ax.plot(exp_spec[:, 0], exp_spec[:, 1], label='experiment')
ax.plot(wavenum, lineshape, label='eann')
ax.set_xlim((0, 4000))
# ax.set_ylim((-500, 20000))
ax.set_xlabel(r'Wavenumber (cm$^{-1}$)',size=14)
ax.set_ylabel(r'n($\omega$)$\alpha$($\omega$) (cm$^{-1}$)',size=14)
ax.legend(fontsize=14)
plt.savefig('ir.png', dpi=800)
# plt.show()

t = jnp.arange(0, len(corr))*dt
fig, ax = plt.subplots(figsize=(7,5))
ax.plot(t, corr)
ax.set_xlabel(r'Time (ps)',size=14)
ax.set_ylabel(r'Correlation function',size=14)
ax.legend(fontsize=14)
plt.savefig('tcf_ir.png', dpi=800)
# plt.show()
