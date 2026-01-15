import numpy as np 
import matplotlib.pyplot as plt 
import torch 
import torch.nn as nn 
import torch.nn.functional as F
from  torch.utils.data import DataLoader, SubsetRandomSampler
import torch.optim
from torchvision import datasets,transforms

  
### supervised
 
### 3 feature levels
 
class OneLevel(nn.Module):
    def __init__(self, channel, feat_map, kernel):
        super(OneLevel, self).__init__()
        
        # Encoder: shallow with small 3x3 filters
        self.encoder = nn.Sequential(
            nn.Conv2d(channel, feat_map, kernel_size=kernel, stride=1),    # 8x8
            nn.ReLU(),
            nn.Conv2d(feat_map, 4*feat_map, kernel_size=kernel, stride=1), # 16x16
            nn.ReLU(),
            nn.Conv2d(4*feat_map, 8*feat_map, kernel_size=kernel, stride=1),  # 16x16
            nn.ReLU(),


        )
        # Decoder: output 1 channel for grayscale
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8*feat_map, 4*feat_map, kernel_size=kernel, stride=1), # 8x8 -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(4*feat_map, feat_map, kernel_size=kernel, stride=1), # 8x8 -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(feat_map, channel, kernel_size=kernel, stride=1),  # 16x16 -> 8x8
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.encoder(x)
        reconstructed = self.decoder(features)
        return reconstructed, features




class LevelNets(nn.Module):
    """
    Three independent autoencoders in one class.
    Each autoencoder has its own encoder & decoder.
    """
    def __init__(self, channel, feat_map):
        super().__init__()
        self.net1 = OneLevel(channel, feat_map, kernel=3)
        self.net2 = OneLevel(channel, feat_map, kernel=5)
        self.net3 = OneLevel(channel, feat_map, kernel=7)  # num_classes unused

    def forward(self, x):
        # independent reconstructions
        recon1, feat1 = self.net1(x)
        recon2, feat2 = self.net2(x)
        recon3, feat3 = self.net3(x)
        return recon1, recon2, recon3, feat1, feat2, feat3




class OneSide(nn.Module):
    def __init__(self,channel,feat_map):
        super(OneSide, self).__init__()
        
        # Encoder: very deep with larger filters
        self.encoder = nn.Sequential(
            nn.Conv2d(channel, feat_map, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(feat_map, feat_map, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(feat_map, feat_map, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(feat_map, feat_map, kernel_size=3, stride=1),
            nn.ReLU(),


        )
        # Decoder: output 1 channel for grayscale
        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(feat_map, feat_map, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.ConvTranspose2d(feat_map, feat_map, kernel_size=3, stride=1),
            nn.ReLU(),
            # Mirror Conv2 & Conv1
            nn.ConvTranspose2d(feat_map, feat_map, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.ConvTranspose2d(feat_map, channel, kernel_size=3, stride=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.encoder(x)
        reconstructed = self.decoder(features)
        return reconstructed, features


class SideNets(nn.Module):
    """
    5 independent OneSides, each processing a specific patch of the input image.
    Input x: [batch, 1, 8, 8]
    """
    def __init__(self,channel, feat_map):
        super().__init__()
        self.side1 = OneSide(channel, feat_map)  # top-left
        self.side2 = OneSide(channel, feat_map)  # top-right
        self.side3 = OneSide(channel, feat_map)  # bottom-left
        self.side4 = OneSide(channel, feat_map)  # bottom-right
        self.side5 = OneSide(channel, feat_map)  # center

    def forward(self, x):
        B, C, H, W = x.shape
        hh, hw = H // 2, W // 2
        cs = min(H, W) // 2

        # Patches
        patch1 = x[:, :, 0:hh, 0:hw]                 # top-left
        patch2 = x[:, :, 0:hh, W-hw:W]               # top-right
        patch3 = x[:, :, H-hh:H, 0:hw]               # bottom-left
        patch4 = x[:, :, H-hh:H, W-hw:W]             # bottom-right

        ch0 = (H - cs) // 2
        ch1 = ch0 + cs
        cw0 = (W - cs) // 2
        cw1 = cw0 + cs
        patch5 = x[:, :, ch0:ch1, cw0:cw1]           # center

        # Forward through each OneSide
        recon1, feat1 = self.side1(patch1)
        recon2, feat2 = self.side2(patch2)
        recon3, feat3 = self.side3(patch3)
        recon4, feat4 = self.side4(patch4)
        recon5, feat5 = self.side5(patch5)
        #print(recon5.shape)
        return recon1, recon2, recon3, recon4, recon5, feat1, feat2, feat3, feat4, feat5


