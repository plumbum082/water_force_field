#!/usr/bin/env python3
import sys
import linecache
import numpy as np
def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()

boxlen1=get_line_context('laststruct.xyz',2).split()[2]
boxlen2=get_line_context('laststruct.xyz',2).split()[3]
boxlen3=get_line_context('laststruct.xyz',2).split()[4]
# print(boxlen)
boxlen1=(format(float(boxlen1),'.3f'))
boxlen2=(format(float(boxlen2),'.3f'))
boxlen3=(format(float(boxlen3),'.3f'))

pos=[]
for i in range(3,1539):
    a=get_line_context('laststruct.xyz',i)
    b=a.split()
    c=[ float(w) for w in b[1:4] ]
    d=np.array(c)
    pos.append(c)

#boxlen=sys.argv[2]

print("""CRYST1   %s   %s   %s  90.00  90.00  90.00 P 1           1
MODEL        1"""%(boxlen1, boxlen2, boxlen3))
for i in range(512):
    print('HETATM {:4d}  O   HOH A{:>4d}     {:7.3f} {:>7.3f} {:7.3f}  1.00  0.00           O'.format(3*i+1, i+1, pos[3*i][0],pos[3*i][1],pos[3*i][2]))
    print('HETATM {:4d}  H1  HOH A{:>4d}     {:7.3f} {:>7.3f} {:7.3f}  1.00  0.00           H'.format(3*i+2, i+1, pos[3*i+1][0],pos[3*i+1][1],pos[3*i+1][2]))
    print('HETATM {:4d}  H2  HOH A{:>4d}     {:7.3f} {:>7.3f} {:7.3f}  1.00  0.00           H'.format(3*i+3, i+1, pos[3*i+2][0],pos[3*i+2][1],pos[3*i+2][2]))

print("""END""")



