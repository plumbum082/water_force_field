#!/usr/bin/env python3
import sys
import linecache
import numpy as np
def get_line_context(file_path, line_number):
    return linecache.getline(file_path,line_number).strip()
xmer=sys.argv[1]
nframe = int(sys.argv[2])
mpt = xmer+'_intmpt'
mpd = xmer+'_intmpd'
ccd = xmer+'_intccd'
file1 = open('cbs_'+xmer,'w')
for i in range(1,nframe+1):
    a1=get_line_context(mpt,i)
    t=float(a1)  # avtz
    a2=get_line_context(mpd,i)
    d=float(a2)  #avdz
    cbs = (1+1/2.375)*t - (1/2.375)*d
    diff=cbs-d
    b=get_line_context(ccd,i)
    cc=float(b)
    print(diff+cc,file=file1)
