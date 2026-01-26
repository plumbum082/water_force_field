import numpy as np
from scipy.spatial import cKDTree
import random

import numpy as np
from scipy.spatial.distance import cdist

import pickle
import numpy as np
import mdtraj as md
import sys
import numpy as np
import MDAnalysis as mda
from MDAnalysis.coordinates import XYZ
from MDAnalysis.lib.distances import distance_array
# import random
import jax
import jax.numpy as jnp
import os

import linecache
def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()

# data[xmer] = {'pos':positions*10, 'box':boxes*10, 'energy': E_all ,'force': F_all*0.1}

runname=sys.argv[1]
with open('tempdata/data_512water_eann_'+runname+'.pickle', 'rb') as f:
    data=pickle.load(f)

positions=data['512water']['pos']
boxes=data['512water']['box']
uncertainties=np.load('tempdata/local_uncertainties_'+runname+'.npy')

cutoff = 3.4 # first solvation shell from rdf
cluster_sizes = [2, 3, 4, 5]  # dimer to pentamer
size_ratios=[1, 1.5, 2, 2.5]
cluster_prob = np.array(size_ratios) / np.sum(size_ratios)
print('cluster_prob',cluster_prob)

cluster_sets = {n: [] for n in cluster_sizes}  # stores unique clusters of each size
cluster_counts = {n: 0 for n in cluster_sizes}    # counts of each size
cluster_boxes = {n: [] for n in cluster_sizes}

# random_seed=42
random.seed(42)

for t in range(len(positions)):

    # if rng is None:
    #     rng = np.random.default_rng()
    rng = np.random.default_rng()
    # rng = random.Random(random_seed)

    # Only oxygen atoms
    oxy_uncert = uncertainties[t][::3]
    
    lower_percentile=95
    upper_percentile=99.9
    alpha=1.0
    n_select=5

    # --- candidate pool ---
    L = np.percentile(oxy_uncert, lower_percentile)
    U = np.percentile(oxy_uncert, upper_percentile)
    mask = (oxy_uncert >= L) & (oxy_uncert <= U)
    pool_idx = np.where(mask)[0]

    # if pool_idx.size == 0:
    #     return []  # nothing to pick

    u_pool = oxy_uncert[pool_idx]
    # weights ∝ u^alpha
    weights = u_pool ** alpha
    weights /= weights.sum()

    selected_idx = []
    remaining = pool_idx.tolist()

    while len(selected_idx) < n_select and remaining:
        # draw one index according to weights
        i = rng.choice(remaining, p=weights)
        selected_idx.append(i)
 
    # Sort oxygen atoms by uncertainty (descending)
    # sorted_oxygens = oxygen_idx[np.argsort(-oxy_uncert)]

    o_pos = positions[t][::3]  # oxygen positions, shape (512, 3)
    box_length=boxes[t][0][0]
    box = np.array([box_length, box_length, box_length, 90, 90, 90]) 
    # box = cell[t]  # box vectors (for PBC)

    dist_matrix = distance_array(o_pos, o_pos, box)
    np.fill_diagonal(dist_matrix, np.inf)

    centers = selected_idx #random.sample(range(n_waters), n_samples_per_frame)
    
    used_sets = {n: [] for n in cluster_sizes}

    for center in centers: #range(n_waters):
        neighbors = np.where(dist_matrix[center] < cutoff)[0].tolist()

        # Skip if not enough neighbors for any size
        # if len(neighbors) < min(cluster_sizes) - 1:
        #     continue

        # Sample one cluster size randomly
        target_size = random.choices(cluster_sizes, weights=cluster_prob)[0]
        if len(neighbors) < target_size - 1:
            continue

        selected = random.sample(neighbors, target_size - 1)
        cluster_atoms = [center] + selected
        cluster_fr_atoms = [t] + cluster_atoms

        # sorted_cluster = tuple(sorted(cluster_atoms))
        sorted_cluster = sorted(cluster_atoms)

        if sorted_cluster not in used_sets[target_size]:
            used_sets[target_size].append(sorted_cluster)
            # cluster_sets[target_size].add(sorted_cluster)

            cluster_sets[target_size].append(cluster_fr_atoms)
            cluster_counts[target_size] += 1
            cluster_boxes[target_size].append(np.array([box[0],box[1],box[2]]))

print(runname,"Cluster counts:")
tot=0
for size in sorted(cluster_counts):
    tot=tot+cluster_counts[size]
    cluster_sets[size]=np.array(cluster_sets[size])
    # print(f"{size}-mer: {cluster_counts[size]} clusters",cluster_sets[size].shape)
    np.savetxt(f'idx/idx_{runname}_{size}mer',cluster_sets[size],fmt='%d')
print('tot',tot)

import jax.numpy as jnp
from jax import vmap

def wrap_single_cluster(positions, box):
    """
    Wrap a single cluster of m water molecules using O atoms only.

    Parameters
    ----------
    positions : (m*3, 3) jnp.ndarray
        Atom positions ordered as [O, H1, H2, O, H1, H2, ...]
    box : (3,) jnp.ndarray
        Box lengths (orthorhombic box)

    Returns
    -------
    wrapped_positions : (m*3, 3) jnp.ndarray
        Wrapped atom positions, O atoms wrapped and Hs rebuilt from relative geometry.
    """
    box = jnp.asarray(box, dtype=float)

    o_pos  = positions[::3]   # shape (m, 3)
    h1_pos = positions[1::3]
    h2_pos = positions[2::3]

    center_o = o_pos[0]  # use first O as center

    # Compute H relative vectors
    h1_rel = h1_pos - o_pos
    h2_rel = h2_pos - o_pos

    # Wrap O atoms relative to center O using minimum image convention
    delta = o_pos - center_o
    delta -= box * jnp.round(delta / box)
    o_wrapped = center_o + delta

    # Rebuild H positions
    h1_wrapped = o_wrapped + h1_rel
    h2_wrapped = o_wrapped + h2_rel

    # Interleave to match [O, H1, H2, O, H1, H2, ...]
    wrapped = jnp.zeros_like(positions)
    wrapped = wrapped.at[::3].set(o_wrapped)
    wrapped = wrapped.at[1::3].set(h1_wrapped)
    wrapped = wrapped.at[2::3].set(h2_wrapped)

    return wrapped

wrap_all_clusters = vmap(wrap_single_cluster, in_axes=(0,0), out_axes=(0))


data_pos={}

for size in list(cluster_sets.keys()):
    f=cluster_sets[size]
    xn=size
    cnt=f.shape[0]
    pos=np.zeros((cnt,3*xn,3),dtype=np.float64)
    for i in range(cnt):
        frame = positions[f[i][0]]
        for j in range(xn):
            pos[i][3*j:3*j+3] = frame[3*f[i][j+1]:3*f[i][j+1]+3]
    box=cluster_boxes[size]
    wrapped_pos = wrap_all_clusters(jnp.array(pos), jnp.array(box))
    print(size,wrapped_pos.shape)
    data_pos[size]=wrapped_pos

with open('tempdata/data_pos_'+runname+'.pickle', 'wb') as f:
    pickle.dump(data_pos, f)




