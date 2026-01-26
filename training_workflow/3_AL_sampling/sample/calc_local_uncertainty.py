#!/usr/bin/env python
import numpy as np
import jax
import jax.numpy as jnp

from jax_md import partition, space
from jax import vmap, jit, value_and_grad

from jax.config import config
config.update("jax_debug_nans", True)
config.update("jax_enable_x64", True)

import pickle

import ase
import ase.geometry
import numpy as np
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.optimize import BFGS

def calc_aggregated_uncertainties(
    atom_pos: np.ndarray,
    unit_cell: np.ndarray,
    atomic_uncertainties: np.ndarray,
    boundary_conditions: np.ndarray = np.ones(3, dtype=bool),
    r_cut: float = 4.0,
) -> np.ndarray:
    """Calculate the locally aggregated uncertainties for a single structure

    Args:
        atom_pos: Atomic positions, shape=(n_atoms, 3)
        unit_cell: Unit cell, shape=(3, 3)
        atomic_uncertainties: Atomic force uncertainties, shape=(n_atoms, 3)
        boundary_conditions: Array of booleans indicating boundary conditions,
            shape=(3)
        r_cut: Cutoff radius defining the aggregation region

    Returns:
        Aggregated uncertainties for each atom, shape=(n_atoms)
    """
    radii = ase.geometry.get_distances(
        atom_pos, cell=unit_cell, pbc=boundary_conditions
    )[1]
    mask = radii < r_cut
    unc_mean = atomic_uncertainties.mean(axis=-1)
    return (mask * unc_mean[np.newaxis, :]).sum(axis=1) / mask.sum(axis=1)


classdict=[]
for T in ['280k','300k','320k']:
    for density in ['0.90', '0.96', '1.00', '1.04', '1.10']:
        classdict.append(T+'_'+density)

# runname='300k_1.00'

for runname in classdict:
    with open('tempdata/data_512water_eann_'+runname+'.pickle', 'rb') as f:
        data=pickle.load(f)

    # fs : numpy.ndarray
    #     size of `n_models x n_frames x n_atoms x 3`
    # fs_devi = np.linalg.norm(np.std(fs, axis=0), axis=-1)  

    fs=data['512water']['force']
    nframe_atomic_uncertainties=np.std(fs, axis=0)
    print(nframe_atomic_uncertainties.shape)

    local_uncertainty=[]
    for i in range(len(nframe_atomic_uncertainties)):
        val=calc_aggregated_uncertainties(
            data['512water']['pos'][i],
            data['512water']['box'][i],
            nframe_atomic_uncertainties[i])
        local_uncertainty.append(val)

    local_uncertainty=np.array(local_uncertainty)
    print(local_uncertainty.shape)
    np.save('tempdata/local_uncertainties_'+runname+'.npy',local_uncertainty)
