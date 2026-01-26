import mdtraj as md
import numpy as np
import linecache
def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()

# Load XYZ trajectory using MDtraj
xyz_file = 'simulation.pos_0.xyz'
topology_file = 'water256_298k.pdb'  # PDB file for topology information
trajectory = md.load(xyz_file, top=topology_file)
n_frames = trajectory.n_frames
n_atoms = trajectory.n_atoms

# box = np.zeros((n_frames,3,3), dtype = np.float64)
box_lengths = np.zeros((n_frames,3), dtype = np.float64)
for i in range(n_frames):
    L = float(get_line_context(xyz_file,i*(n_atoms+2)+2).split()[2])
    # box[i] = np.array([[L,0,0],[0,L,0],[0,0,L]])
    box_lengths[i] = np.array([[L,L,L]])
box_angles = np.tile([90.,90.,90.],(n_frames,1))
xyz = trajectory.xyz * 10

# Save as DCD
dcd_file = 'simulation.pos_0.dcd'
# trajectory.save_dcd(dcd_file, unitcell_vectors=box)

with md.formats.DCDTrajectoryFile(dcd_file, mode='w') as dcd:
    dcd.write(xyz, box_lengths, box_angles)

