import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from pathlib import Path
import copy
import json
from models import *
from dataloader import *


#EWC for each branch independently.  Pass a sub-model (encoder+decoder) to compute fisher and penalty.


class EWC:

    def __init__(self, model, dataloader, device): #fisher_multiplier=1000):
        self.model = model  # can be model.net1, model.net2, or model.net3
        self.device = device

        self.params = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad} # Save parameters after training


        self.fisher = self._compute_fisher(dataloader)

    def _compute_fisher(self, dataloader):
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}
        self.model.eval()
        criterion = nn.MSELoss()
        print("Computing Fisher...")
        for batch_idx, (images, _) in enumerate(dataloader):
            images = images.to(self.device)
            self.model.zero_grad()
            reconstructed, _ = self.model(images)
            loss = criterion(reconstructed, images)
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.grad is not None and p.requires_grad:
                    fisher[n] += p.grad.data ** 2 / len(dataloader)
        print("Done Fisher.")
        return fisher

    def penalty(self,current_model=None):
      
        loss = 0
        for n, p in current_model.named_parameters():
            if p.requires_grad and n in self.fisher:
                loss += (self.fisher[n] * (p - self.params[n]) ** 2).sum()
        return loss 

 

# Train model with N independent autoencoders (LevelNets:3 or SideNets:5). EWC is applied independently per branch.


def train_autoencoders_independent(
    model,
    dataloader,
    epochs,
    device,
    all_ewc_data=None,
    ewc_lambda=1.0,
    learn_rate=0.001

):

    model = model.to(device)
    recon_criterion = nn.MSELoss()

    # Detect autoencoder branches automatically   : self.net1 , self.net2 , self.net3   for  LevelNets and  self.side1 self.side2 self.side3 self.side4 self.side5 for SideNets
    branch_names = [name for name in dir(model) if name.startswith("net") or name.startswith("side")] 
    optimizers = {b: torch.optim.Adam(getattr(model, b).parameters(), lr=learn_rate) for b in branch_names}

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_recon = 0
        total_ewc_val = 0

        for batch_idx, (images, _) in enumerate(dataloader):
            images = images.to(device)
            #print(_)
            # Forward pass dynamically depending on the model
            outputs = model(images)  # tuple: recon1,...,reconN, feat1,...featN (model.py)
            n = len(branch_names)
            recon_list = outputs[:n]
            feat_list  = outputs[n:]

           
            for b_idx, branch_name in enumerate(branch_names):  # Train each branch independently
                optimizer = optimizers[branch_name]
                optimizer.zero_grad()

                

               
                if branch_name.startswith("side"):
                    ######  create crops from the input image
                    B, C, H, W = images.shape
                    hh, hw = H // 2, W // 2
                    cs = min(H, W) // 2

                    # Patches
                    patch1 = images[:, :, 0:hh, 0:hw]                 # top-left
                    patch2 = images[:, :, 0:hh, W-hw:W]               # top-right
                    patch3 = images[:, :, H-hh:H, 0:hw]               # bottom-left
                    patch4 = images[:, :, H-hh:H, W-hw:W]             # bottom-right

                    ch0 = (H - cs) // 2
                    ch1 = ch0 + cs
                    cw0 = (W - cs) // 2
                    cw1 = cw0 + cs
                    patch5 = images[:, :, ch0:ch1, cw0:cw1]           # center

                    #print(branch_name)
                    if branch_name == "side1":
                        patch = patch1   # top-left
                    elif branch_name == "side2":
                        patch = patch2  # top-right      
                    elif branch_name == "side3":    
                        patch = patch3  # bottom-left
                    elif branch_name == "side4":
                        patch = patch4 # bottom-right                   
                    elif branch_name == "side5":
                        patch = patch5   # center         

                    loss = recon_criterion(recon_list[b_idx], patch)
                else: #branch_name.startswith("net"):`
                    loss = recon_criterion(recon_list[b_idx], images)
               
                ewc_loss = 0
                if all_ewc_data:
                    for task_ewc in all_ewc_data:
                        if branch_name in task_ewc:
                            ewc_loss += task_ewc[branch_name].penalty(getattr(model, branch_name))
                total = loss + ewc_lambda * ewc_loss
                total.backward()
                optimizer.step()

                total_loss += total.item()
                total_recon += loss.item()
                total_ewc_val += (ewc_loss.item() if all_ewc_data else 0)

        print(f"Epoch {epoch+1}/{epochs} | Total Loss: {total_loss/len(dataloader):.6f} | "
              f"Recon Loss: {total_recon/len(dataloader):.6f} | "
              f"EWC Loss: {total_ewc_val/len(dataloader):.6f}", end='\r',flush=True)

    return model
