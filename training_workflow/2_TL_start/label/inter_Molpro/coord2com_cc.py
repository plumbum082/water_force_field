#/usr/bin/env/ python3
import sys
import os
import numpy as np

#somedir=sys.argv[1]          #'./trimer/'
#n=int(sys.argv[2])                #nmer

import pickle
with open('data_pos_candidate.pickle','rb') as ifile:
    data_all=pickle.load(ifile)

data=data_all[2] ##
print(2,data.shape)

for i in range(data.shape[0]):
    pos=[]
    for j in range(data.shape[1]):
        a=np.array2string(data[i,j,:],separator=' ')
        pos.append(a[1:-1])
    if not os.path.exists('ccsdt_avdz/dimer_'+str(i+1)):
        os.makedirs('ccsdt_avdz/dimer_'+str(i+1))
    comf=open('ccsdt_avdz/dimer_'+str(i+1)+'/input.com','w') ##
    comf.write("""
memory,300,m
gthresh,energy=1.d-8,orbital=1.d-8,grid=1.d-8
symmetry,nosym
orient,noorient
angstrom
geometry={
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
}
basis=avdz

rhf
ccsd(t)-f12
e_tot=energy

dummy,4,5,6
rhf
ccsd(t)-f12
e_1=energy

dummy,1,2,3
rhf
ccsd(t)-f12
e_2=energy

e_int=e_tot-e_1-e_2
"""%(pos[0],pos[1],pos[2],pos[3],pos[4],pos[5]))


data=data_all[3] ##
print(3,data.shape)

for i in range(data.shape[0]):
    pos=[]
    for j in range(data.shape[1]):
        a=np.array2string(data[i,j,:],separator=' ')
        pos.append(a[1:-1])
    if not os.path.exists('ccsdt_avdz/trimer_'+str(i+1)):
        os.makedirs('ccsdt_avdz/trimer_'+str(i+1))
    comf=open('ccsdt_avdz/trimer_'+str(i+1)+'/input.com','w')
    comf.write("""
memory,300,m
gthresh,energy=1.d-8,orbital=1.d-8,grid=1.d-8
symmetry,nosym
orient,noorient
angstrom
geometry={
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
}
basis=avdz

rhf
ccsd(t)-f12
e_tot=energy

dummy,4,5,6,7,8,9
rhf
ccsd(t)-f12
e_1=energy

dummy,1,2,3,7,8,9
rhf
ccsd(t)-f12
e_2=energy

dummy,1,2,3,4,5,6
rhf
ccsd(t)-f12
e_3=energy

e_int=e_tot-e_1-e_2-e_3
"""%(pos[0],pos[1],pos[2],pos[3],pos[4],pos[5],pos[6],pos[7],pos[8]))

data=data_all[4] ##
print(4,data.shape)

for i in range(data.shape[0]):
    pos=[]
    for j in range(data.shape[1]):
        a=np.array2string(data[i,j,:],separator=' ')
        pos.append(a[1:-1])
    if not os.path.exists('ccsdt_avdz/4mer_'+str(i+1)):
        os.makedirs('ccsdt_avdz/4mer_'+str(i+1))
    comf=open('ccsdt_avdz/4mer_'+str(i+1)+'/input.com','w')
    comf.write("""
memory,300,m
gthresh,energy=1.d-8,orbital=1.d-8,grid=1.d-8
symmetry,nosym
orient,noorient
angstrom
geometry={
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
}
basis=avdz

rhf
ccsd(t)-f12
e_tot=energy

dummy,4,5,6,7,8,9,10,11,12
rhf
ccsd(t)-f12
e_1=energy

dummy,1,2,3,7,8,9,10,11,12
rhf
ccsd(t)-f12
e_2=energy

dummy,1,2,3,4,5,6,10,11,12
rhf
ccsd(t)-f12
e_3=energy

dummy,1,2,3,4,5,6,7,8,9
rhf
ccsd(t)-f12
e_4=energy

e_int=e_tot-e_1-e_2-e_3-e_4
"""%(pos[0],pos[1],pos[2],pos[3],pos[4],pos[5],pos[6],pos[7],pos[8],pos[9],pos[10],pos[11]))

data=data_all[5] ##
print(5,data.shape)

for i in range(data.shape[0]):
    pos=[]
    for j in range(data.shape[1]):
        a=np.array2string(data[i,j,:],separator=' ')
        pos.append(a[1:-1])
    if not os.path.exists('ccsdt_avdz/5mer_'+str(i+1)):
        os.makedirs('ccsdt_avdz/5mer_'+str(i+1))
    comf=open('ccsdt_avdz/5mer_'+str(i+1)+'/input.com','w')
    comf.write("""
memory,300,m
gthresh,energy=1.d-8,orbital=1.d-8,grid=1.d-8
symmetry,nosym
orient,noorient
angstrom
geometry={
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
O %30s
H %30s
H %30s
}
basis=avdz

rhf
ccsd(t)-f12
e_tot=energy

dummy,4,5,6,7,8,9,10,11,12,13,14,15
rhf
ccsd(t)-f12
e_1=energy


dummy,1,2,3,7,8,9,10,11,12,13,14,15
rhf
ccsd(t)-f12
e_2=energy


dummy,1,2,3,4,5,6,10,11,12,13,14,15
rhf
ccsd(t)-f12
e_3=energy


dummy,1,2,3,4,5,6,7,8,9,13,14,15
rhf
ccsd(t)-f12
e_4=energy


dummy,1,2,3,4,5,6,7,8,9,10,11,12
rhf
ccsd(t)-f12
e_5=energy

e_int=e_tot-e_1-e_2-e_3-e_4-e_5
"""%(pos[0],pos[1],pos[2],pos[3],pos[4],pos[5],pos[6],pos[7],pos[8],pos[9],pos[10],pos[11],pos[12],pos[13],pos[14]))
