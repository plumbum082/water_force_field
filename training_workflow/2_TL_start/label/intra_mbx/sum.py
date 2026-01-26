#!/usr/bin/env python3
import sys
import linecache
import numpy as np

def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()

xmer=sys.argv[1]     #dimer trimer 4mer 5mer 4k
n=int(sys.argv[2])+1 #1421 2214 2090 6647 4000
x=int(sys.argv[3])+1 #2 3 4 5 5
enex=sys.argv[4]     #ene2 ene3 ene4 ene5 ene5b

efile=open("./eintra_"+xmer+"_kcal",'w')
for i in range(1,n):
    c=0
    for j in range(1,x):
        a=get_line_context("./energy/"+enex+"_"+str(i),j)
        b=float(a)
        c+=b
    print(c,file=efile)
