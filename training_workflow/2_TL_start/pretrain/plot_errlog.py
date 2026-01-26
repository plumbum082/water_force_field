#!/usr/bin/env python3
import numpy as np
import sys
import linecache
import matplotlib.pyplot as plt

def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()

filename='./nn.err'
n=int(sys.argv[1])

epoch=[]
ene_trn=[]
f_trn=[]
ene_tst=[]
f_tst=[]

for i in range(3,n+1):
    a=get_line_context(filename,i)
    b=a.split()
    epoch.append(int(b[1]))
    ene_trn.append(float(b[7]))
    f_trn.append(float(b[8]))
    ene_tst.append(float(b[11]))
    f_tst.append(float(b[12]))

num_rows = 1
num_cols = 2
fig, axes = plt.subplots(num_rows, num_cols, figsize=(10, 6))

axes = axes.flatten()
ax=axes[0]
ax.plot(epoch,ene_trn,label='train')
ax.plot(epoch,ene_tst,label='test')
ax.set_xlabel('Epoch',size=14)
ax.set_ylabel('energy err',size=14)

ax=axes[1]
ax.plot(epoch,f_trn,label='train')
ax.plot(epoch,f_tst,label='test')
ax.set_xlabel('Epoch',size=14)
ax.set_ylabel('force err',size=14)

plt.legend(fontsize=14)
plt.savefig('loss.png')
# plt.show()

