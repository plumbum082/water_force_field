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

n_trajs = []
for p in [txt for txt in os.listdir('./') if txt.endswith('npy') and txt.startswith('p_')]:
    poss = np.load('./'+p)
    for j in range(2):
        n_trajs.append(poss[j])
n_trajs = np.array(n_trajs)
np.save('n_trajs',n_trajs)
print(n_trajs.shape)

# n_trajs = np.load('n_trajs.npy')*10
# print(n_trajs.shape)
