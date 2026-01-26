#!/usr/bin/env python3
import numpy as np
import sys
numb=np.loadtxt(sys.argv[1],dtype=int)
numb_s=np.sort(numb)
numb_su=np.unique(numb_s)
for i in range(numb_su.shape[0]-1,-1,-1):
    print(numb_su[i])

    
