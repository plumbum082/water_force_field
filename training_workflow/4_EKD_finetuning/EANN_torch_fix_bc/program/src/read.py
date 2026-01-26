import os
import gc
import torch
import numpy as np
from src.read_data import *
from src.get_info_of_rank import *
from src.gpu_sel import *
# used for DDP
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# open a file for output information in iterations
fout=open('nn.err','w')
fout.write("REANN Package used for fitting energy and tensorial Property\n")

# global parameters for input_nn
start_table=0                  # 0 for energy 1 for force 2 for dipole 3 for transition dipole moment 4 for polarizability
table_coor=0                   # 0: cartestion coordinates used 1: fraction coordinates used
table_init=0                   # 1: a pretrained or restart  
nblock = 1                     # nblock>=2  resduial NN block will be employed nblock=1: simple feedforward nn
ratio=0.9                      # ratio for vaildation
#==========================================================
Epoch=10000                  # total numbers of epochs for fitting 
patience_epoch=500              # patience epoch  Number of epochs with no improvement after which learning rate will be reduced. 
decay_factor=0.6               # Factor by which the learning rate will be reduced. new_lr = lr * factor.      
print_epoch=10                 # number of epoch to calculate and print the error
# adam parameter                 
start_lr=0.001                  # initial learning rate
end_lr=1e-4                    # final learning rate
#==========================================================
# regularization coefficence
re_ceff=0.0                 # L2 normalization cofficient
batchsize_b=32                  # batch size 
batchsize_c=32                  # batch size
e_ceff=1.0                    # weight of energy
init_f = 5                 # initial force weight in loss function
final_f = 5e-1                # final force weight in loss function
nl=[256,128,64,32]                  # NN structure
dropout_p=[0.0,0.0,0.0]           # dropout probability for each hidden layer
activate = 'Relu_like'          # default "Tanh_like", optional "Relu_like"
queue_size=10
table_norm= False
find_unused = False
DDP_backend="nccl"
# floder to save the data
floder_b="./"
floder_c="./"
dtype='float64'   #float32/float64
#======================read input_nn=================================================================
with open('para/input_nn','r') as f1:
   while True:
      tmp=f1.readline()
      if not tmp: break
      string=tmp.strip()
      if len(string)!=0:
          if string[0]=='#':
              pass
          else:
              m=string.split('#')
              exec(m[0])

if dtype=='float64':
    torch_dtype=torch.float64
    np_dtype=np.float64
else:
    torch_dtype=torch.float32
    np_dtype=np.float32

# set the default type as double
torch.set_default_dtype(torch_dtype)

#======================read input_density=============================================
# defalut values in input_density
nipsin=2
cutoff=6.0
nwave=12
with open('para/input_density','r') as f1:
   while True:
      tmp=f1.readline()
      if not tmp: break
      string=tmp.strip()
      if len(string)!=0:
          if string[0]=='#':
             pass
          else:
             m=string.split('#')
             exec(m[0])

#================ end of read parameter from input file================================

# define the outputneuron of NN
if start_table<=2:
   outputneuron=1
elif start_table==3:
   outputneuron=3
elif start_table==4:
   outputneuron=1

#========================use for read rs/inta or generate rs/inta================
maxnumtype=len(atomtype)
if 'rs' in locals().keys():
   rs=torch.from_numpy(np.array(rs,dtype=np_dtype))
   inta=torch.from_numpy(np.array(inta,dtype=np_dtype))
   nwave=rs.shape[1]
else:
   inta=torch.ones((maxnumtype,nwave))*0.4
   rs=torch.stack([torch.linspace(0,cutoff,nwave) for itype in range(maxnumtype)],dim=0)

# increase the nipsin
nipsin+=1
norbit=nipsin*nwave
nl.insert(0,norbit)

#=============================================================================
floder_bulk_train=floder_b+"train/"
floder_bulk_test=floder_b+"test/"
# obtain the number of system
floderlist_bulk=[floder_bulk_train,floder_bulk_test]

floder_cluster_train=floder_c+"train/"
floder_cluster_test=floder_c+"test/"
# obtain the number of system
floderlist_cluster=[floder_cluster_train,floder_cluster_test]


# read the configurations and physical properties
if start_table==0 or start_table==1:
    numpoint_b,atom_b,mass_b,numatoms_b,scalmatrix_b,period_table_b,coor_b,pot_b,force_b=  \
    Read_data(floderlist_bulk,1,start_table=start_table)
    numpoint_c,atom_c,mass_c,numatoms_c,scalmatrix_c,period_table_c,coor_c,pot_c,force_c=  \
    Read_data(floderlist_cluster,1,start_table=start_table)
    
# elif start_table==2 or start_table==3:
#     numpoint,atom,mass,numatoms,scalmatrix,period_table,coor,dip,force=  \
#     Read_data(floderlist,3)
# else:
#     numpoint,atom,mass,numatoms,scalmatrix,period_table,coor,pol,force=  \
#     Read_data(floderlist,9)

#============================convert form the list to torch.tensor=========================
numpoint_b=np.array(numpoint_b,dtype=np.int64)
numatoms_b=np.array(numatoms_b,dtype=np.int64)

numpoint_c=np.array(numpoint_c,dtype=np.int64)
numatoms_c=np.array(numatoms_c,dtype=np.int64)

# here the double is used to scal the potential with a high accuracy
initpot=0.0
if start_table<=1:
    pot_b=np.array(pot_b,dtype=np.float64).reshape(-1)
    pot_c=np.array(pot_c,dtype=np.float64).reshape(-1)
#     initpot=np.sum(pot)/np.sum(numatoms)
#     pot=pot-initpot*numatoms
# get the total number configuration for train/test
ntotpoint_b=0
for ipoint in numpoint_b:
    ntotpoint_b+=ipoint
ntotpoint_c=0
for ipoint in numpoint_c:
    ntotpoint_c+=ipoint

#define golbal var
if numpoint_b[1]==0: 
    numpoint_b[0]=int(ntotpoint_b*ratio)
    numpoint_b[1]=ntotpoint_b-numpoint_b[0]

ntrain_vec_b=0
for ipoint in range(numpoint_b[0]):
    ntrain_vec_b+=numatoms_b[ipoint]*3

ntest_vec_b=0
for ipoint in range(numpoint_b[0],ntotpoint_b):
    ntest_vec_b+=numatoms_b[ipoint]*3


if numpoint_c[1]==0: 
    numpoint_c[0]=int(ntotpoint_c*ratio)
    numpoint_c[1]=ntotpoint_c-numpoint_c[0]

ntrain_vec_c=0
for ipoint in range(numpoint_c[0]):
    ntrain_vec_c+=numatoms_c[ipoint]*3

ntest_vec_c=0
for ipoint in range(numpoint_c[0],ntotpoint_c):
    ntest_vec_c+=numatoms_c[ipoint]*3


# parallel process the variable  
#=====================environment for select the GPU in free=================================================
local_rank = int(os.environ.get("LOCAL_RANK"))
local_size = int(os.environ.get("LOCAL_WORLD_SIZE"))

if local_size==1 and local_rank==0: gpu_sel()

world_size = int(os.environ.get("WORLD_SIZE"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu",local_rank)
dist.init_process_group(backend=DDP_backend)
a=torch.empty(100000,device=device)  # used for apply some memory to prevent two process on the smae gpu

# device the batchsize to each rank
batchsize_b=int(batchsize_b/world_size)
batchsize_c=int(batchsize_c/world_size)
# devide the work on each rank
# get the shifts and atom_index of each neighbor for train

rank=dist.get_rank()

# ---------------------
# Bulk: TRAIN SPLIT
# ---------------------
rank_begin=int(np.ceil(numpoint_b[0]/world_size))*rank
rank_end=min(int(np.ceil(numpoint_b[0]/world_size))*(rank+1),numpoint_b[0])
range_train_b=[rank_begin,rank_end]
com_coor_train_b,force_train_b,numatoms_train_b,species_train_b,atom_index_train_b,shifts_train_b=\
get_info_of_rank(range_train_b,atom_b,atomtype,mass_b,numatoms_b,scalmatrix_b,period_table_b,coor_b,force_b,\
start_table,table_coor,neigh_atoms,batchsize_b,cutoff,device,np_dtype)
# ---------------------
# Bulk: TEST SPLIT
# ---------------------
# get the shifts and atom_index of each neighbor for test
rank_begin=int(np.ceil(numpoint_b[1]/world_size))*rank
rank_end=min(int(np.ceil(numpoint_b[1]/world_size))*(rank+1),numpoint_b[1])
range_test_b=[numpoint_b[0]+rank_begin,numpoint_b[0]+rank_end]
com_coor_test_b,force_test_b,numatoms_test_b,species_test_b,atom_index_test_b,shifts_test_b=\
get_info_of_rank(range_test_b,atom_b,atomtype,mass_b,numatoms_b,scalmatrix_b,period_table_b,coor_b,force_b,\
start_table,table_coor,neigh_atoms,batchsize_b,cutoff,device,np_dtype)

# ---------------------
# Cluster: TRAIN SPLIT
# ---------------------
rank_begin=int(np.ceil(numpoint_c[0]/world_size))*rank
rank_end=min(int(np.ceil(numpoint_c[0]/world_size))*(rank+1),numpoint_c[0])
range_train_c=[rank_begin,rank_end]
com_coor_train_c,force_train_c,numatoms_train_c,species_train_c,atom_index_train_c,shifts_train_c=\
get_info_of_rank(range_train_c,atom_c,atomtype,mass_c,numatoms_c,scalmatrix_c,period_table_c,coor_c,force_c,\
start_table,table_coor,neigh_atoms,batchsize_c,cutoff,device,np_dtype)
# ---------------------
# Cluster: TEST SPLIT
# ---------------------
# get the shifts and atom_index of each neighbor for test
rank_begin=int(np.ceil(numpoint_c[1]/world_size))*rank
rank_end=min(int(np.ceil(numpoint_c[1]/world_size))*(rank+1),numpoint_c[1])
range_test_c=[numpoint_c[0]+rank_begin,numpoint_c[0]+rank_end]
com_coor_test_c,force_test_c,numatoms_test_c,species_test_c,atom_index_test_c,shifts_test_c=\
get_info_of_rank(range_test_c,atom_c,atomtype,mass_c,numatoms_c,scalmatrix_c,period_table_c,coor_c,force_c,\
start_table,table_coor,neigh_atoms,batchsize_c,cutoff,device,np_dtype)

# nprop is the number of properties used for training in the same NN  if start_table==1: nprop=2 else nprop=1
nprop=1
if start_table==1: 
    pot_train_b=torch.from_numpy(np.array(pot_b[range_train_b[0]:range_train_b[1]],dtype=np_dtype))
    pot_test_b=torch.from_numpy(np.array(pot_b[range_test_b[0]:range_test_b[1]],dtype=np_dtype))
    abpropset_train_b=(pot_train_b,force_train_b)
    abpropset_test_b=(pot_test_b,force_test_b)
    nprop=2
    test_nele_b=torch.empty(nprop)
    train_nele_b=torch.empty(nprop)
    train_nele_b[0]=numpoint_b[0]
    train_nele_b[1]=ntrain_vec_b
    test_nele_b[0]=numpoint_b[1] 
    test_nele_b[1]=ntest_vec_b

    pot_train_c=torch.from_numpy(np.array(pot_c[range_train_c[0]:range_train_c[1]],dtype=np_dtype))
    pot_test_c=torch.from_numpy(np.array(pot_c[range_test_c[0]:range_test_c[1]],dtype=np_dtype))
    abpropset_train_c=(pot_train_c,force_train_c)
    abpropset_test_c=(pot_test_c,force_test_c)
    nprop=2
    test_nele_c=torch.empty(nprop)
    train_nele_c=torch.empty(nprop)
    train_nele_c[0]=numpoint_c[0]
    train_nele_c[1]=ntrain_vec_c
    test_nele_c[0]=numpoint_c[1] 
    test_nele_c[1]=ntest_vec_c
   
if start_table==0: 
    pot_train_b=torch.from_numpy(np.array(pot_b[range_train_b[0]:range_train_b[1]],dtype=np_dtype))
    pot_test_b=torch.from_numpy(np.array(pot_b[range_test_b[0]:range_test_b[1]],dtype=np_dtype))
    abpropset_train_b=(pot_train_b,)
    abpropset_test_b=(pot_test_b,)
    test_nele_b=torch.empty(nprop)
    train_nele_b=torch.empty(nprop)
    train_nele_b[0]=numpoint_b[0] 
    test_nele_b[0]=numpoint_b[1]

    pot_train_c=torch.from_numpy(np.array(pot_c[range_train_c[0]:range_train_c[1]],dtype=np_dtype))
    pot_test_c=torch.from_numpy(np.array(pot_c[range_test_c[0]:range_test_c[1]],dtype=np_dtype))
    abpropset_train_c=(pot_train_c,)
    abpropset_test_c=(pot_test_c,)
    test_nele_c=torch.empty(nprop)
    train_nele_c=torch.empty(nprop)
    train_nele_c[0]=numpoint_c[0] 
    test_nele_c[0]=numpoint_c[1]


# if start_table==2 or start_table==3: 
#     dip_train=torch.from_numpy(np.array(dip[range_train[0]:range_train[1]],dtype=np_dtype))
#     dip_test=torch.from_numpy(np.array(dip[range_test[0]:range_test[1]],dtype=np_dtype))
#     abpropset_train=(dip_train,)
#     abpropset_test=(dip_test,)
#     test_nele=torch.empty(nprop)
#     train_nele=torch.empty(nprop)
#     train_nele[0]=numpoint[0]*3
#     test_nele[0]=numpoint[1]*3

# if start_table==4: 
#     pol_train=torch.from_numpy(np.array(pol[range_train[0]:range_train[1]],dtype=np_dtype))
#     pol_test=torch.from_numpy(np.array(pol[range_test[0]:range_test[1]],dtype=np_dtype))
#     abpropset_train=(pol_train,)
#     abpropset_test=(pol_test,)
#     test_nele=torch.empty(nprop)
#     train_nele=torch.empty(nprop)
#     train_nele[0]=numpoint[0]*9
#     test_nele[0]=numpoint[1]*9 

# delete the original coordiante
del coor_b,mass_b,numatoms_b,atom_b,scalmatrix_b,period_table_b
if start_table==0: del pot_b
if start_table==1: del pot_b,force_b

del coor_c,mass_c,numatoms_c,atom_c,scalmatrix_c,period_table_c
if start_table==0: del pot_c
if start_table==1: del pot_c,force_c
# if start_table==2 and start_table==3: del dip
# if start_table==4: del pol
gc.collect()
    
#======================================================
# random list of index
prop_ceff=torch.ones(2,device=device)
prop_ceff[0]=e_ceff
prop_ceff[1]=init_f
patience_epoch=patience_epoch/print_epoch

# dropout_p for each hidden layer
dropout_p=np.array(dropout_p,dtype=np_dtype)
