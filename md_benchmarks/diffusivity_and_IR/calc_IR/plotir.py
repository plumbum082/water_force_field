import matplotlib.pyplot as plt
import matplotlib.animation as ani
import numpy as np
import scienceplots
plt.style.use(['science', 'no-latex'])
plt.rcParams['axes.unicode_minus']=False
import matplotlib.style
import matplotlib as mpl
from cycler import cycler
mpl.rcParams['axes.prop_cycle'] = cycler(color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'])

data = np.loadtxt('lineshape',dtype=np.float32)
wavenum, lineshape = data[:,0], data[:,1]
fig, ax = plt.subplots(figsize=(5,4))
exp_spec = np.loadtxt('exp_IR_water')
ax.plot(exp_spec[:, 0], exp_spec[:, 1], '--', label='Experiment')
ax.plot(wavenum, lineshape, label='EANN+DMFF')
ax.set_xlim((0, 4000))
# ax.set_ylim((-500, 20000))
ax.set_xlabel(r'Wavenumber (cm$^{-1}$)',size=11)
ax.set_ylabel(r'n($\omega$)$\alpha$($\omega$) (cm$^{-1}$)',size=11)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('ir_0.png', dpi=1200)
# plt.show()
