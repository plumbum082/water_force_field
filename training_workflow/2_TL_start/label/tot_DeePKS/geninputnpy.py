import numpy as np
import pickle

with open('../data_pos_candidate.pickle','rb') as ifile:
    data_pos=pickle.load(ifile)

xmers=['dimer','trimer','4mer','5mer']

for nmer in list(data_pos.keys()):

    positions = data_pos[nmer]
    xmer = xmers[nmer-2]
    print(nmer,'pos',positions.shape)
    np.save('systems/'+xmer+'/coord.npy',positions)
