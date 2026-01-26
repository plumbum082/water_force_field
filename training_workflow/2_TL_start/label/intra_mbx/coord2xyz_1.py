#!/usr/bin/env python3

import sys
import linecache
import numpy as np

import pickle
with open('../data_pos_candidate.pickle','rb') as ifile:
    data_pos=pickle.load(ifile)

xmer='dimer'
n=2
data=data_pos[n]
print(data.shape)
for i in range(data.shape[0]):
    frame=data[i]
    for j in range(n):
        fxyz=open('xyz_1/'+xmer+'_'+str(i+1)+'_'+str(j+1)+'.xyz','w')
        pos=frame[3*j:3*j+3]
        print("""3
        0.0""",file=fxyz)
        print("O     {:7.3f} {:>7.3f} {:7.3f}".format(pos[0][0],pos[0][1],pos[0][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[1][0],pos[1][1],pos[1][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[2][0],pos[2][1],pos[2][2]),file=fxyz)
        fxyz.close()

xmer='trimer'
n=3
data=data_pos[n]
print(data.shape)
for i in range(data.shape[0]):
    frame=data[i]
    for j in range(n):
        fxyz=open('xyz_1/'+xmer+'_'+str(i+1)+'_'+str(j+1)+'.xyz','w')
        pos=frame[3*j:3*j+3]
        print("""3
        0.0""",file=fxyz)
        print("O     {:7.3f} {:>7.3f} {:7.3f}".format(pos[0][0],pos[0][1],pos[0][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[1][0],pos[1][1],pos[1][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[2][0],pos[2][1],pos[2][2]),file=fxyz)
        fxyz.close()

xmer='4mer'
n=4
data=data_pos[n]
print(data.shape)
for i in range(data.shape[0]):
    frame=data[i]
    for j in range(n):
        fxyz=open('xyz_1/'+xmer+'_'+str(i+1)+'_'+str(j+1)+'.xyz','w')
        pos=frame[3*j:3*j+3]
        print("""3
        0.0""",file=fxyz)
        print("O     {:7.3f} {:>7.3f} {:7.3f}".format(pos[0][0],pos[0][1],pos[0][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[1][0],pos[1][1],pos[1][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[2][0],pos[2][1],pos[2][2]),file=fxyz)
        fxyz.close()

xmer='5mer'
n=5
data=data_pos[n]
print(data.shape)
for i in range(data.shape[0]):
    frame=data[i]
    for j in range(n):
        fxyz=open('xyz_1/'+xmer+'_'+str(i+1)+'_'+str(j+1)+'.xyz','w')
        pos=frame[3*j:3*j+3]
        print("""3
        0.0""",file=fxyz)
        print("O     {:7.3f} {:>7.3f} {:7.3f}".format(pos[0][0],pos[0][1],pos[0][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[1][0],pos[1][1],pos[1][2]),file=fxyz)
        print("H     {:7.3f} {:>7.3f} {:7.3f}".format(pos[2][0],pos[2][1],pos[2][2]),file=fxyz)
        fxyz.close()

