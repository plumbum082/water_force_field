import numpy as np
import pickle

cluster_sizes=[2,3,4,5]
pos_all={n:[] for n in cluster_sizes}
classid={n:[] for n in cluster_sizes}

classdict=[]
for T in ['280k','300k','320k']:
    for density in ['0.90', '0.96', '1.00', '1.04', '1.10']:
        classdict.append(T+'_'+density)

fcid=open('classinfo','w')
classinfo={n: {2:0,3:0,4:0,5:0} for n in range(15)}

for i,runname in enumerate(classdict):
    with open('./tempdata/data_pos_'+runname+'.pickle', 'rb') as fi:
        data=pickle.load(fi)
    for n in cluster_sizes:
        pos_all[n].append(data[n])
        classid[n].append(np.tile(i,len(data[n])))
        classinfo[i][n]=len(data[n])

for n in cluster_sizes:
    pos_all[n]=np.concatenate(pos_all[n])
    classid[n]=np.concatenate(classid[n])
    print(n,pos_all[n].shape,classid[n].shape)


with open('./data_pos_candidate.pickle', 'wb') as f:
    pickle.dump(pos_all, f)
with open('./data_classid_candidate.pickle', 'wb') as f:
    pickle.dump(classid, f)

print('#classname dimer trimer tetramer pentamer',file=fcid)

for i in range(15):
    print(classdict[i],classinfo[i][2],classinfo[i][3],classinfo[i][4],classinfo[i][5],file=fcid)
