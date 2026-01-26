import torch
import torch.nn as nn
import numpy as np
import torch.distributed as dist


def Optimize(fout,prop_ceff,nprop,train_nele_b,test_nele_b,train_nele_c,test_nele_c,init_f,final_f,start_lr,end_lr,print_epoch,Epoch,data_train_b,data_test_b,data_train_c,data_test_c,\
Prop_class,loss_fn,optim,scheduler,ema,PES_Normal,device,PES_Lammps=None): 

    rank=dist.get_rank()
    best_loss=1e30*torch.ones(1,device=device)    
    # print('train_nele_c',train_nele_c)
    
    cluster_iter = iter(data_train_c)

    for iepoch in range(Epoch): 
        # set the model to train
        Prop_class.train()
        lossprop_b=torch.zeros(nprop,device=device)  
        lossprop_c=torch.zeros(nprop,device=device)
        
        nclusters_samples=0
        nclusters_samples_vec=0

        for ib, data_b in enumerate(data_train_b):
            # ---- BULK TRAINING ----
            abProp_b, cart_b, numatoms_b, species_b, atom_index_b, shifts_b = data_b
            pred_b = Prop_class(cart_b, numatoms_b, species_b, atom_index_b, shifts_b)
            loss_b = loss_fn(pred_b, abProp_b)
            lossprop_b += loss_b.detach()
            bulk_loss = torch.sum(loss_b * prop_ceff[0:nprop])  
            # clear the gradients of param
            #optim.zero_grad()
            optim.zero_grad(set_to_none=True)
            #print(torch.cuda.memory_allocated)
            # obtain the gradients
            bulk_loss.backward()
            optim.step() 

            optim.zero_grad(set_to_none=True)

            try:
                data_c = next(cluster_iter)

            except StopIteration:
                cluster_iter = iter(data_train_c)
                data_c = next(cluster_iter)

            abProp_c, cart_c, numatoms_c, species_c, atom_index_c, shifts_c = data_c
            pred_c = Prop_class(cart_c, numatoms_c, species_c, atom_index_c, shifts_c)

            # print('numatoms_c',numatoms_c)

            loss_c = loss_fn(pred_c, abProp_c)
            lossprop_c += loss_c.detach()
            cluster_loss = torch.sum(loss_c * prop_ceff[0:nprop])
            nclusters_samples+=cart_b.shape[0]
            nclusters_samples_vec+=numatoms_c.sum().item() * 3
            
            cluster_loss.backward()
            optim.step() 

    #    for data in data_train:
    #       abProp,cart,numatoms,species,atom_index,shifts=data
    #       loss=loss_fn(Prop_class(cart,numatoms,species,atom_index,shifts),abProp)
    #       lossprop+=loss.detach()
    #       loss=torch.sum(torch.mul(loss,prop_ceff[0:nprop]))
    #       # clear the gradients of param
    #       #optim.zero_grad()
    #       optim.zero_grad(set_to_none=True)
    #       #print(torch.cuda.memory_allocated)
    #       # obtain the gradients
    #       loss.backward()
    #       optim.step()   

            #doing the exponential moving average update the EMA parameters
            ema.update()
    
        #  print the error of vailadation and test each print_epoch
        if np.mod(iepoch,print_epoch)==0:
            # apply the EMA parameters to evaluate
            ema.apply_shadow()
            # set the model to eval for used in the model
            Prop_class.eval()
            # all_reduce the rmse form the training process 
            # here we dont need to recalculate the training error for saving the computation
            dist.all_reduce(lossprop_b,op=dist.ReduceOp.SUM)
            dist.all_reduce(lossprop_c,op=dist.ReduceOp.SUM)
            loss_b=torch.sum(lossprop_b)
            loss_c=torch.sum(lossprop_c)
            
            # get the current rank and print the error in rank 0
            if rank==0:
                lossprop_b=torch.sqrt(lossprop_b.detach().cpu()/train_nele_b)
                train_nele_c_part=torch.empty(2)
                train_nele_c_part[0]=nclusters_samples
                train_nele_c_part[1]=nclusters_samples_vec
                lossprop_c=torch.sqrt(lossprop_c.detach().cpu()/train_nele_c_part) #train_nele_c)
                lr=optim.param_groups[0]["lr"]
                fout.write("{:5} {:4} {:15} {:5e}  {} ".format("Epoch=",iepoch,"learning rate",lr,"train error:"))
                for error in lossprop_b:
                    fout.write('{:10.5f} '.format(error))
                for error in lossprop_c:
                    fout.write('{:10.5f} '.format(error))
            
            # calculate the test error
            lossprop_b=torch.zeros(nprop,device=device)
            for data_b in data_test_b:
                abProp_b,cart_b,numatoms_b,species_b,atom_index_b,shifts_b=data_b
                loss_b=loss_fn(Prop_class(cart_b,numatoms_b,species_b,atom_index_b,shifts_b,\
                create_graph=False),abProp_b)
                lossprop_b=lossprop_b+loss_b.detach()
            
            lossprop_c=torch.zeros(nprop,device=device)
            for data_c in data_test_c:
                abProp_c,cart_c,numatoms_c,species_c,atom_index_c,shifts_c=data_c
                loss_c=loss_fn(Prop_class(cart_c,numatoms_c,species_c,atom_index_c,shifts_c,\
                create_graph=False),abProp_c)
                lossprop_c=lossprop_c+loss_c.detach()

            # all_reduce the rmse
            dist.all_reduce(lossprop_b,op=dist.ReduceOp.SUM)
            dist.all_reduce(lossprop_c,op=dist.ReduceOp.SUM)
            loss=torch.sum(lossprop_b)+torch.sum(lossprop_c)
            scheduler.step(loss)
            lr=optim.param_groups[0]["lr"]
            f_ceff=init_f+(final_f-init_f)*(lr-start_lr)/(end_lr-start_lr+1e-8)
            prop_ceff[1]=f_ceff
            #  save the best model
            if (lossprop_b[0]+lossprop_c[0])<best_loss[0]:
                if rank == 0:
                    state = {'eannparam': Prop_class.state_dict(), 'optimizer': optim.state_dict()}
                    torch.save(state, "./EANN.pth")
                    best_loss[0]=lossprop_b[0]+lossprop_c[0]
                    PES_Normal.jit_pes()
                    if PES_Lammps:
                        PES_Lammps.jit_pes()
            
            # restore the model for continue training
            ema.restore()
            if rank==0:
                lossprop_b=torch.sqrt(lossprop_b.detach().cpu()/test_nele_b)
                lossprop_c=torch.sqrt(lossprop_c.detach().cpu()/test_nele_c)
                fout.write('{} '.format("test error:"))
                for error in lossprop_b:
                    fout.write('{:10.5f} '.format(error))
                for error in lossprop_c:
                    fout.write('{:10.5f} '.format(error))
                # if stop criterion
                fout.write("\n")
                fout.flush()
            if lr==end_lr: break

