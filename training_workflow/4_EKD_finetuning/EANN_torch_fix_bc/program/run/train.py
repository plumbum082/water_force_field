#! /usr/bin/env python3
import time
from src.read import *
from src.dataloader import *
from src.optimize import *
from src.density import *
from src.MODEL import *
from src.EMA import *
if activate=='Tanh_like':
    from src.activate import Tanh_like as actfun
else:
    from src.activate import Relu_like as actfun

if start_table==0:
    from src.Property_energy import *
elif start_table==1:
    from src.Property_force import *
elif start_table==2:
    from src.Property_DM import *
elif start_table==3:
    from src.Property_TDM import *
elif start_table==4:
    from src.Property_POL import *
from src.cpu_gpu import *
from src.Loss import *
PES_Lammps=None
if start_table<=1:
    import pes.script_PES as PES_Normal
    import lammps.script_PES as PES_Lammps

elif start_table==2:
    import dm.script_PES as PES_Normal
elif start_table==3:
    import tdm.script_PES as PES_Normal
elif start_table==4:
    import pol.script_PES as PES_Normal

#==============================train data loader===================================
dataloader_train_b=DataLoader(com_coor_train_b,abpropset_train_b,numatoms_train_b,\
species_train_b,atom_index_train_b,shifts_train_b,batchsize_b,shuffle=False)
dataloader_train_c=DataLoader(com_coor_train_c,abpropset_train_c,numatoms_train_c,\
species_train_c,atom_index_train_c,shifts_train_c,batchsize_c,shuffle=False)
#=================================test data loader=================================
dataloader_test_b=DataLoader(com_coor_test_b,abpropset_test_b,numatoms_test_b,\
species_test_b,atom_index_test_b,shifts_test_b,batchsize_b,shuffle=False)
dataloader_test_c=DataLoader(com_coor_test_c,abpropset_test_c,numatoms_test_c,\
species_test_c,atom_index_test_c,shifts_test_c,batchsize_c,shuffle=False)
# dataloader used for load the mini-batch data
if torch.cuda.is_available(): 
    data_train_b=CudaDataLoader(dataloader_train_b,device,queue_size=queue_size)
    data_test_b=CudaDataLoader(dataloader_test_b,device,queue_size=queue_size)
    data_train_c=CudaDataLoader(dataloader_train_c,device,queue_size=queue_size)
    data_test_c=CudaDataLoader(dataloader_test_c,device,queue_size=queue_size)
else:
    data_train_b=dataloader_train_b
    data_test_b=dataloader_test_b
    data_train_c=dataloader_train_c
    data_test_c=dataloader_test_c
#=======================density======================================================
getdensity=GetDensity(rs,inta,cutoff,neigh_atoms,nipsin,norbit)
#==============================nn module=================================
nnmod=NNMod(maxnumtype,outputneuron,atomtype,nblock,list(nl),dropout_p,actfun,initpot=initpot,table_norm=table_norm)
nnmodlist=[nnmod]
if start_table == 4:
    nnmod1=NNMod(maxnumtype,outputneuron,atomtype,nblock,list(nl),dropout_p,actfun,table_norm=table_norm)
    nnmod2=NNMod(maxnumtype,outputneuron,atomtype,nblock,list(nl),dropout_p,actfun,table_norm=table_norm)
    nnmodlist.append(nnmod1)
    nnmodlist.append(nnmod2)
#=========================create the module=========================================
Prop_class=Property(getdensity,nnmodlist).to(device)  # to device must be included

##  used for syncbn to synchronizate the mean and variabce of bn 
#Prop_class=torch.nn.SyncBatchNorm.convert_sync_batchnorm(Prop_class).to(device)
if world_size>1:
    if torch.cuda.is_available():
        Prop_class = DDP(Prop_class, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=find_unused)
    else:
        Prop_class = DDP(Prop_class, find_unused_parameters=find_unused)

#define the loss function
loss_fn=Loss()

#define optimizer
optim=torch.optim.AdamW(Prop_class.parameters(), lr=start_lr, weight_decay=re_ceff)

# learning rate scheduler 
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,factor=decay_factor,patience=patience_epoch,min_lr=end_lr)

# load the model from EANN.pth
if table_init==1:
    if torch.cuda.is_available():
        device1=device
    else:
        device1="cpu"
    checkpoint = torch.load("EANN.pth",map_location=torch.device(device1))
    Prop_class.load_state_dict(checkpoint['eannparam'])
    optim.load_state_dict(checkpoint['optimizer'])
    optim.param_groups[0]["lr"]=start_lr
    # if optim.param_groups[0]["lr"]>start_lr: optim.param_groups[0]["lr"]=start_lr  #for restart with a learning rate 
    # if optim.param_groups[0]["lr"]<end_lr: optim.param_groups[0]["lr"]=start_lr  #for restart with a learning rate 
    lr=optim.param_groups[0]["lr"]
    f_ceff=init_f+(final_f-init_f)*(lr-start_lr)/(end_lr-start_lr+1e-8)
    prop_ceff[1]=f_ceff


ema = EMA(Prop_class, 0.999)
#==========================================================
if dist.get_rank()==0:
    fout.write(time.strftime("%Y-%m-%d-%H_%M_%S \n", time.localtime()))
    fout.flush()
    for name, m in Prop_class.named_parameters():
        print(name)
#==========================================================
Optimize(fout,prop_ceff,nprop,train_nele_b,test_nele_b,train_nele_c,test_nele_c,init_f,final_f,start_lr,end_lr,print_epoch,Epoch,\
data_train_b,data_test_b,data_train_c,data_test_c,Prop_class,loss_fn,optim,scheduler,ema,PES_Normal,device,PES_Lammps=PES_Lammps)
if dist.get_rank()==0:
    fout.write(time.strftime("%Y-%m-%d-%H_%M_%S \n", time.localtime()))
    fout.write("terminated normal\n")
    fout.close()
