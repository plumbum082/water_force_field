import numpy as np
import matplotlib.pyplot as plt
import scipy
import os

def autocorr(x, max_delay=None):
    N = len(x)
    if max_delay is None:
       max_delay = N-1
    result = scipy.signal.correlate(x, x, mode='full')
    z = result[result.size // 2:]
    # normalize
    for i in range(max_delay+1):
        z[i] /= N - i
    return z[:(max_delay+1)]

v_list = [txt for txt in os.listdir('./') if txt.endswith('npy') and txt.startswith('v_')]

tcfss = []
for v in v_list:
    vels = np.load(v)
    tcfs = np.zeros([2, 256, 3, 4001])
    for j in range(2):
        for k in range(256):
            for l in range(3):
                tcfs[j, k, l] = autocorr(vels[j, :, k, l], max_delay=4000)
    tcfss.append(tcfs)

tcf = np.average(np.array(tcfss), axis=(0, 1, 2, 3))
np.savetxt('tcf', tcf)

# tcf = np.loadtxt('tcf')
t = np.arange(0, 2.0001, 0.0005)
plt.plot(t, tcf*10**(2))
print(np.trapz(tcf, dx=0.0005)*10**(2))
plt.xlabel('t(ps)')
plt.ylabel(r'TCF(Å$^2$/ps$^2$)')
plt.savefig('tcf.png', dpi=800)
plt.close()

integral = scipy.integrate.cumtrapz(y=tcf, dx=0.0005, initial=0)
# # plt.figure()
plt.plot(t, integral*10**(2))
plt.xlabel('t(ps)')
plt.ylabel(r'Diffusion coefficient(Å$^2$/ps$^2$)')
plt.savefig('dc.png', dpi=800)
plt.close()


from scipy.stats import bootstrap
from scipy.stats import norm

np.save('tcfss', tcfss)
# tcfss = np.load('tcfss.npy')
tcf_ns = []
for i in range(len(v_list)):
    for j in range(2):
        tcf_ns.append(tcfss[i][j])
tcf_n = np.average(np.array(tcf_ns), axis=(1, 2))
integrals = []
for i in range(2*len(v_list)):
    integrals.append(scipy.integrate.cumtrapz(y=tcf_n[i], dx=0.0005, initial=0))
integrals = np.array(integrals)

dcs = []
for i in range(len(integrals)):
    dcs.append(integrals[i][-1])
print('dcs',len(dcs),np.average(dcs)*10**(2))

rng = np.random.default_rng()
dcs = (dcs,)
res = bootstrap(dcs, np.average, n_resamples = 100, axis=0, confidence_level=0.95, random_state=rng)
print('res:confint',res.confidence_interval)
print('res:stderr',res.standard_error.shape,res.standard_error*10**(2))
print('res:distrib',res.bootstrap_distribution.shape,np.std(res.bootstrap_distribution*10**(2), ddof=1))

fig, ax = plt.subplots()
# x = np.linspace(3, 5)
# pdf = norm.pdf(x, loc=integral[-1], scale=res.standard_error)
# ax.plot(x, pdf)
ax.hist(res.bootstrap_distribution, bins=25)
# ax.set_title('Normal Approximation of the Bootstrap Distribution')
ax.set_title('Bootstrap Distribution')
ax.set_xlabel('statistic value')
ax.set_ylabel('frequency')
plt.savefig('bootdistrib.png')
