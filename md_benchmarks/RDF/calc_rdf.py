import MDAnalysis as mda
from MDAnalysis.analysis import rdf
import matplotlib.pyplot as plt
import numpy as np
from MDAnalysis.topology.guessers import guess_atom_element
from MDAnalysis.topology.guessers import guess_types
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis as HBA
import MDAnalysis.transformations as trans
from MDAnalysis.analysis import distances
import sys

# data0 = np.genfromtxt('./simulation.out')
# time0 = data0[:,1]
# pot0 = data0[:,3]
# plt.figure(figsize=(10,6))
# plt.plot(time0, pot0, color='tab:blue', label='md')
# plt.ylabel('Potential (kj/mol)', size=12)
# plt.legend(fontsize=14)
# plt.xlabel('Times (ps)', size=12)
# plt.savefig('pot.jpg')
# # plt.show()

font={'family':'sans-serif',
    'style':'normal',
    'weight':'normal',
    'size':10,
    'color':'grey'
}

def get_dmff_uni(traj_file):
    u = mda.Universe(traj_file,dt=0.0005) #load files dt time step
    # read the box information
    cell = []
    fo = open(traj_file,'r') 
    for line in fo.readlines():
        if line.startswith('# CELL(abcABC):'):
            words = line.split("   ")
            cell.append([words[1],words[2],words[3]])
    cell = np.array(cell)
    for iframe in range(len(u.trajectory)):
        ts = u.trajectory[iframe]
        box = cell[iframe]
        ts.dimensions = np.array([box[0], box[1], box[2], 90., 90., 90.])
    return u

def water_rdf_calc(traj_file, stf):
    oxygen = "name O"
    hydrogen = "name H"
    u = get_dmff_uni(traj_file)
    oxy = u.select_atoms(oxygen) # get oxygens
    hyd = u.select_atoms(hydrogen) # get hydrogens
    O_H = rdf.InterRDF(oxy,hyd,nbins=500,range=(0.0,8.0),verbose=True) #nbins Number of bins in the histogram
    O_O = rdf.InterRDF(oxy,oxy,nbins=500,range=(2.0,8.0),verbose=True)
    O_H.run(start=stf)  #start frame of analysis
    O_O.run(start=stf)
    # O_O.rdf[0] = 0
    # H_O.rdf[0:int(nbins*0.13)] = 0
    return O_O, O_H

def xvg_print(name, rdf, g_order, s_order):
    # print('@    s%1d legend  "%s"' %(s_order, name))
    # print('@target g%1d.s%1d' %(g_order, s_order))
    for ii in range(len(rdf.results.bins)):
        print('%15.8f%15.8f' %(rdf.results.bins[ii], rdf.results.rdf[ii]))
    return

# classical
traj_file = './simulation.pos_0.xyz'

rdf11, rdf12 = water_rdf_calc(traj_file, stf=1000)

if True:
    output = sys.stdout
    with open('./EANN_NVT_MD_OO.xvg','w') as f:
        sys.stdout = f
        # print('@ title "RDF-OO"')
        # print('@ xaxis  label "Distance {Angstrom}"')
        # print('@ yaxis  label "RDF counting"')
        xvg_print(name='classical', rdf=rdf11, g_order=0, s_order=0)
    with open('./EANN_NVT_MD_OH.xvg','w') as f:
        sys.stdout = f
        # print('@ title "RDF-OH"')
        # print('@ xaxis  label "Distance {Angstrom}"')
        # print('@ yaxis  label "RDF counting"')
        # xvg_print(name='path integral', rdf=rdf12, g_order=0, s_order=0)
        xvg_print(name='classical', rdf=rdf12, g_order=0, s_order=0)
    sys.stdout = output
sys.exit()
