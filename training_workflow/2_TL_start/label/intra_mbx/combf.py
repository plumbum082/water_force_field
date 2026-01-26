#!/usr/bin/env python3
import numpy as np
import sys
xmer=sys.argv[1]   #dimer trimer 4mer 5mer 4k
n=int(sys.argv[2]) #1421 2214 2090 6647 4000
x=int(sys.argv[3]) #2 3 4 5 5
f=np.zeros((n,3*x,3),dtype=np.float64)
for i in range(n):
    for j in range(x):
        f[i][3*j:3*(j+1)]=np.load('force/'+xmer+'_'+str(i+1)+'_'+str(j+1)+'.npy')
np.save('fintra_'+xmer+'.npy',f)
