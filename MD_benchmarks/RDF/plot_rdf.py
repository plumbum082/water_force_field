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

font={'family':'sans-serif',
    'style':'normal',
    'weight':'normal',
    'size':10,
    'color':'grey'
}

import string
import scienceplots
import matplotlib.style
import matplotlib as mpl
from cycler import cycler
mpl.rcParams['axes.prop_cycle'] = cycler(color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'])

plt.style.use(['science', 'no-latex'])
plt.rcParams['axes.unicode_minus']=False

### OO RDF
plt.rcParams['figure.figsize'] = (3, 3)
u = np.loadtxt('./Soper_2000_298_OO')
exp_r = u.T[0]
exp_rdf = u.T[1]
plt.plot(exp_r,exp_rdf,'--',color='tab:blue',label='Experiment')
u = np.loadtxt('./EANN_NVT_MD_OO.xvg')
exp_r = u.T[0]
exp_rdf = u.T[1]
plt.plot(exp_r,exp_rdf,color='tab:orange',label="PhyNEO model")
ax = plt.gca()
plt.xlim([2.0,8.0])
# plt.tick_params(axis='both',direction='in',labelsize=9)
plt.xlabel('Radius (Angstrom)',fontsize=9)
plt.ylabel('Inter-Radial Distribution (O-O)',fontsize=9)
# plt.legend(fontsize=9,frameon=False,loc='upper right')
plt.legend(fontsize=9,loc='upper right')
plt.savefig('rdf_OO_md.png', dpi=3000, bbox_inches = 'tight')
plt.close()
# plt.show()

### OH RDF
plt.rcParams['figure.figsize'] = (3, 3)
u = np.loadtxt('./Soper_2000_298_OH')
exp_r = u.T[0]
exp_rdf = u.T[1]
plt.plot(exp_r,exp_rdf,'--',color='tab:blue',label='Experiment')
u = np.loadtxt('./EANN_NVT_MD_OH.xvg')
exp_r = u.T[0]
exp_rdf = u.T[1]
plt.plot(exp_r,exp_rdf,color='tab:orange',label="PhyNEO model")
ax = plt.gca()
plt.xlim([0.0,8.0])
plt.ylim([0.0,2.0])
# plt.tick_params(axis='both',direction='in',labelsize=9)
plt.xlabel('Radius (Angstrom)',fontsize=9)
plt.ylabel('Inter-Radial Distribution (O-H)',fontsize=9)
# plt.legend(fontsize=9,frameon=False,loc='upper right')
plt.legend(fontsize=9,loc='upper right')
plt.savefig('rdf_OH_md.png', dpi=3000, bbox_inches = 'tight')
# plt.show()


