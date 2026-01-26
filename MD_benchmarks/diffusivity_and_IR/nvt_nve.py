import sys
import os
import subprocess
import time
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import numpy as np
import jax
from jax import jit, value_and_grad, vmap, pmap, grad, vjp, tree_util, random, custom_jvp
import jax.numpy as jnp
import dmff
dmff.PRECISION = 'float'
dmff.update_jax_precision(dmff.PRECISION)
from dmff.api import Hamiltonian
from dmff.utils import jit_condition
from openmm import *
from openmm.app import * 
from openmm.unit import *
from nblist import NeighborListFreud, NeighborList
import pickle
import mdtraj as md
from functools import partial
from utils import NVT_langevin, calculate_corr_vdipole, calculate_ir, Get_pos
import pickle
from dmff.admp.pme import trim_val_0
from dmff.admp.spatial import v_pbc_shift
from dmff.admp.pairwise import (
    TT_damping_qq_c6_kernel,
    generate_pairwise_interaction,
    slater_disp_damping_kernel,
    slater_sr_kernel,
    TT_damping_qq_kernel
)
from dmff.eann.eann import EANNForce, get_elem_indices
from dmff.admp import pme
pme.DEFAULT_THOLE_WIDTH = 2.6
from intra import onebodyenergy

#compute geometry dependent charge/dispersion
@jit_condition(static_argnums=())
def compute_leading_terms(positions,box):
    n_atoms = len(positions)
    c0 = jnp.zeros(n_atoms)
    c6_list = jnp.zeros(n_atoms)
    box_inv = jnp.linalg.inv(box)
    O = positions[::3]
    H1 = positions[1::3]
    H2 = positions[2::3]
    ROH1 = H1 - O
    ROH2 = H2 - O
    ROH1 = v_pbc_shift(ROH1, box, box_inv)
    ROH2 = v_pbc_shift(ROH2, box, box_inv)
    # compute bond length and bond angle
    dROH1 = jnp.linalg.norm(ROH1, axis=1)
    dROH2 = jnp.linalg.norm(ROH2, axis=1)
    costh = jnp.sum(ROH1 * ROH2, axis=1) / (dROH1 * dROH2)
    angle = jnp.arccos(costh)*180/jnp.pi
    # compute charge
    dipole1 = -0.016858755+0.002287251*angle + 0.239667591*dROH1 + (-0.070483437)*dROH2
    charge_H1 = dipole1/dROH1
    dipole2 = -0.016858755+0.002287251*angle + 0.239667591*dROH2 + (-0.070483437)*dROH1
    charge_H2 = dipole2/dROH2
    charge_O = -(charge_H1 + charge_H2)
    # compute C6
    C6_H1 = (-2.36066199 + (-0.007049238)*angle + 1.949429648*dROH1+ 2.097120784*dROH2) * 0.529**6 * 2625.5
    C6_H2 = (-2.36066199 + (-0.007049238)*angle + 1.949429648*dROH2+ 2.097120784*dROH1) * 0.529**6 * 2625.5
    C6_O = (-8.641301261 + 0.093247893*angle + 11.90395358*(dROH1+ dROH2)) * 0.529**6 * 2625.5
    C6_H1 = trim_val_0(C6_H1)
    C6_H2 = trim_val_0(C6_H2)
    c0 = c0.at[::3].set(charge_O)
    c0 = c0.at[1::3].set(charge_H1)
    c0 = c0.at[2::3].set(charge_H2)
    c6_list = c6_list.at[::3].set(jnp.sqrt(C6_O))
    c6_list = c6_list.at[1::3].set(jnp.sqrt(C6_H1))
    c6_list = c6_list.at[2::3].set(jnp.sqrt(C6_H2))
    return c0, c6_list

#compute isotropic short-range/Tang Tonnies damping for charge-charge interaction/C6,C8,C10 damping for dispersion
@vmap
@jit
def TT_damping_qq_disp_kernel(dr, m, ai, aj, bi, bj, qi, qj, c6i, c6j, c8i, c8j, c10i, c10j):
    a = jnp.sqrt(ai * aj)
    b = jnp.sqrt(bi * bj)
    c6 = c6i * c6j
    c8 = c8i * c8j
    c10 = c10i * c10j
    q = qi * qj
    r = dr * 1.889726878 # convert to bohr
    br = b * r
    br2 = br * br
    br3 = br2 * br
    br4 = br2 * br2
    br5 = br3 * br2
    br6 = br3 * br3
    br7 = br3 * br4
    br8 = br4 * br4
    br9 = br4 * br5
    br10 = br5 * br5
    exp_br = jnp.exp(-br)
    f = 2625.5 * a * exp_br \
        + (-2625.5) * exp_br * (1+br) * q / r \
        + exp_br*(1+br+br2/2+br3/6+br4/24+br5/120+br6/720) * c6 / dr**6 \
        + exp_br*(1+br+br2/2+br3/6+br4/24+br5/120+br6/720+br7/5040+br8/40320) * c8 / dr**8 \
        + exp_br*(1+br+br2/2+br3/6+br4/24+br5/120+br6/720+br7/5040+br8/40320+br9/362880+br10/3628800) * c10 / dr**10

    return f * m

seed = 1
T = 298.15 # temperature
gamma = 1.0
dt = 0.0005 # ps
nout_nvt = 20000      #10ps
nsteps_nvt = 1000000  #500ps
nout = 1
nsteps = 40000       #20ps
batchsize = 2
init_stru = 'water256_298k.pdb'
key = random.PRNGKey(seed)
f_xml = 'forcefield.xml'
r_xml = 'residues.xml'

pdb = PDBFile(init_stru)
pos = jnp.array(pdb.getPositions()._value)
natoms = len(pos)
box = jnp.array(pdb.topology.getPeriodicBoxVectors()._value)

m_O = 15.99943
m_H = 1.007947
mass = jnp.tile(jnp.array([m_O, m_H, m_H]), natoms//3)

# set up various force calculators
H = Hamiltonian(f_xml)
Topology.loadBondDefinitions(r_xml)
disp_generator, pme_generator, EANN_generator = H.getGenerators()
rc = 0.8
# generator stores all force field parameters    
pots = H.createPotential(pdb.topology, nonbondedMethod=PME, nonbondedCutoff=rc*nanometer, step_pol=5)
pot_disp = pots.dmff_potentials['ADMPDispForce']
pot_pme = pots.dmff_potentials['ADMPPmeForce']
TT_damping_qq_disp = generate_pairwise_interaction(TT_damping_qq_disp_kernel, static_args={})
pot_EANN = pots.dmff_potentials['EANNForce']

#load params
paramset = H.getParameters()
params_pme = paramset['ADMPPmeForce']
params_disp = paramset['ADMPDispForce'] 
params_eann = paramset['EANNForce']

map_atomtype = pots.meta["ADMPPmeForce_map_atomtype"]
map_poltype = pots.meta["ADMPPmeForce_map_poltype"]
map_atype_disp = pots.meta["ADMPDispForce_map_atomtype"]

cov_map = pots.meta["cov_map"]
# nbl2 = NeighborListFreud(box, rc, cov_map)
# nbl2.allocate(pos)
nbl = NeighborList(box, rc, cov_map)
nbl.allocate(pos)

# construct inputs
# positions = jnp.array(pdb.positions._value)
# a, b, c = pdb.topology.getPeriodicBoxVectors()
# box = jnp.array([a._value, b._value, c._value])
# L = box[0][0]
# params = {
#         'pos': positions,
#         'box': box,
#         }
# with open('pos_box_0.pickle', 'wb') as f:
#     pickle.dump(params, f, protocol=pickle.HIGHEST_PROTOCOL)

# neighbor list
# self.nbl = nblist.NeighborListFreud(box, rc, pots.meta["cov_map"])
# self.nbl.allocate(positions)
# pairs = self.nbl.pairs
# cov_map = pots.meta["cov_map"]
# nbl = nblist.NeighborList(box, rc, cov_map)
# nbl.allocate(positions)

@jit
def admp_calculator(positions, box, pairs, params):
    # box = jnp.array([[L,0,0],[0,L,0],[0,0,L]])          
    
    positions = positions * 10
    box = box * 10
    # params = {
    #         'pos': positions,
    #         'box': box,
    #         }
    # with open('pos_box_0.pickle', 'wb') as f:
    #     pickle.dump(params, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    c0, c6_list = compute_leading_terms(positions,box) # compute fluctuated leading terms
    Q_local = params_pme["Q_local"][map_atomtype]
    Q_local = Q_local.at[:,0].set(c0)  # change fixed charge into fluctuated one
    pol = params_pme["pol"][map_poltype]
    tholes = params_pme["thole"][map_poltype]
    c8_list = jnp.sqrt(params_disp["C8"][map_atype_disp]*1e8)
    c10_list = jnp.sqrt(params_disp["C10"][map_atype_disp]*1e10)
    c_list = jnp.vstack((c6_list, c8_list, c10_list))
    a_list = (params_disp["A"][map_atype_disp] / 2625.5)
    b_list = params_disp["B"][map_atype_disp] * 0.0529177249 
    q_list = params_disp["Q"][map_atype_disp]
    E_pme = pme_generator.pme_force.get_energy(
            positions, box, pairs, Q_local, pol, tholes, pme_generator.mScales, pme_generator.pScales, pme_generator.dScales
            )    
    E_disp = disp_generator.disp_pme_force.get_energy(positions, box, pairs, c_list.T, disp_generator.mScales)
    E_sr = TT_damping_qq_disp(positions, box, pairs, disp_generator.mScales, a_list, b_list,  c0, c_list[0], c_list[1], c_list[2])
    
    E_intra = onebodyenergy(positions, box)  # compute intramolecular energy     

    n_elem, elem_indices = get_elem_indices(pdb.topology)
    mlmodel = EANNForce(n_elem, elem_indices, n_gto=12, nipsin=2, rc=4)
    E_eann = mlmodel.get_energy(positions, box, pairs, params_eann)
    
    return E_pme - E_disp + E_sr + E_intra + E_eann

# @jit
# def efunc(pos, box, pairs, params):
#     return jnp.array(eann_force.get_energy(pos*10, box*10, pairs, params['energy']))

@jit
def potential2(pos, box, params):
    # newnblist
    nblist = nbl.nblist.update(pos, box=box)
    pairs_0 = nblist.idx.T
    nbond = cov_map[pairs_0[:, 0], pairs_0[:, 1]]
    pairs = jnp.concatenate([pairs_0, nbond[:, None]], axis=1)
    # nblist = nbl.nblist.update(pos)
    # pairs = nblist.idx.T
    return admp_calculator(pos, box, pairs, params)

def nvt_sample(init_stru, params, key, logfile, dcdfile):
    Sample_func = NVT_langevin(init_stru, potential2)
    key, subkey = random.split(key)
    state = Sample_func.get_init_state(T, subkey)
    Sample_func.set_condition(gamma, T, dt, nout_nvt, nsteps_nvt)
    key, subkey = random.split(key)
    # traj = Sample_func.run_nvt(state, params, key, logfile, dcdfile)
    traj = Sample_func.nvt_nout(state, params, subkey)
    Sample_func.save_dcd(traj, dcdfile)
    return traj, key

import time
time1=time.time()

state_init, key = nvt_sample(init_stru, paramset, key, 'simulation.log', 'simulation.dcd')

ifile = open('state_init.pickle', 'wb')
pickle.dump(state_init, ifile)
ifile.close()

time2=time.time()
print(time2-time1)

# with open('state_init.pickle','rb') as ifile:
#     state_init = pickle.load(ifile)

state_split = [{key: state_init[key][(20+i*batchsize):(20+(i+1)*batchsize)] for key in state_init} for i in range(len(state_init['pos'][20:])//batchsize)]
Evaluate_func = Get_pos(init_stru, potential2)
Evaluate_func.set_condition(nout, nsteps, dt)
j = 0
for state_s in state_split:
    s, v, p = Evaluate_func.get_poss(state_s, paramset)
    np.save('v_%s'%j, v)
    np.save('p_%s'%j, p)
    j += 1

time3=time.time()
print(time3-time2)
