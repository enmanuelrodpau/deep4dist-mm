
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from attention_module import GatedChannelAttention

# Adapted from: https://github.com/fmenat/DSensDp/blob/main/code/models/single/fusion_layers.py
class LinearSum_(torch.nn.Module):
    def __init__(self, ignore: bool = False):
        super(LinearSum_, self).__init__()
        self.ignore = ignore
    def forward(self, x, **kwargs): 
        if self.ignore:
            return torch.nansum(x, dim=1) 
        else:
            return torch.sum(x, dim=1) 

class UniformSum_(torch.nn.Module):
    def __init__(self, ignore: bool = False):
        super(UniformSum_, self).__init__()
        self.ignore = ignore
    def forward(self, x, **kwargs): 
        if self.ignore:
            return  torch.nanmean(x, dim=1)
        else:
            return torch.mean(x, dim=1)

class Product_(torch.nn.Module):
    def __init__(self, ignore: bool = False):
        super(Product_, self).__init__()
        self.ignore = ignore
    def forward(self, x, **kwargs): 
        if self.ignore:
            x = torch.nan_to_num(x, 1)
        return torch.prod(x, dim=1)

class Stacking_(torch.nn.Module):
    def forward(self, x, **kwargs): 
        return torch.stack(x, dim=1)
       
class Concatenate_(torch.nn.Module):
    def forward(self, x, **kwargs): 
        return torch.cat(x, dim=1)
        
class PerChannelSensorWeightedSum(nn.Module):
    """
    Mix two tensors (vhr, sat) with a learnable per-channel weight w in [0,1]:
        fused = w * vhr + (1 - w) * sat
    w is shared across batch and spatial dims (per-channel).
    """
    def __init__(self, channels: int, init: float = 0.0):
        super().__init__()
        # logits so sigmoid(init)=0.5 when init=0
        self.last_w = init
        self.logits = nn.Parameter(torch.full((1, channels, 1, 1), float(init)))

    def forward(self, feat) -> torch.Tensor:
        vhr = feat[0]
        sat = feat[1]
        w = torch.sigmoid(self.logits)
        with torch.no_grad():
            wt = w.detach()                    
            self.last_w_stats = {
                "mean": wt.mean().item(),
                "std":  wt.std(unbiased=False).item(),
                "min":  wt.min().item(),
                "max":  wt.max().item(),
            }

        return w * vhr + (1.0 - w) * sat

 
class FusionBlock(nn.Module):
    def __init__(self, in_channels: int, fusion_channels: int):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, fusion_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
            nn.ReLU(inplace=True),
        ]
        if in_channels > fusion_channels:
            layers += [
                nn.Conv2d(fusion_channels, fusion_channels, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)



#----------------------------------------------------
# Fusion strategy to use Galileo (multi-class) and VHR (multi-class) at the last layer before the segmentation head of the Unet (adapted for deep supervision)
#----------------------------------------------------
class LateFusionModule(nn.Module):
    def __init__(self, vhr_channels=16, sat_channels=128, fusion_channels=64, num_classes=4, fusion_method="conv", use_gca=True, w_init= 1.0,**kwargs):
        super(LateFusionModule, self).__init__()
        self.w_init = w_init
        self.use_gca = use_gca
        self.fusion_method = fusion_method
        # Project to same depth
        self.vhr_proj = nn.Sequential(
                nn.Conv2d(vhr_channels, fusion_channels, kernel_size=1),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),
        )
        self.sat_proj = nn.Sequential(
                nn.Conv2d(sat_channels, fusion_channels, kernel_size=1),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),
        )
                
        
        
        # Fusion module
        if self.fusion_method=="concat":
            in_channels=fusion_channels*2
                        
            self.fusion_layer = nn.Sequential(
                Concatenate_(),          
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=1,
                    padding=0,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),
            )
            
        elif self.fusion_method=="sum":
            in_channels=fusion_channels
                        
            self.fusion_layer = nn.Sequential(
                Stacking_(),
                LinearSum_(),          
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            )
            
        elif self.fusion_method=="weighted":
            in_channels=fusion_channels
                        
            self.fusion_layer = nn.Sequential(
                PerChannelSensorWeightedSum(fusion_channels, init=self.w_init),          
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            )
            
        elif self.fusion_method=="mean":
            in_channels=fusion_channels
                             
            self.fusion_layer = nn.Sequential(
                Stacking_(),
                UniformSum_(),        
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            )
        elif self.fusion_method=="gca":
            in_channels=fusion_channels*2
                             
            self.fusion_layer = nn.Sequential(
                Concatenate_(),
                GatedChannelAttention(in_channels, 
                after_relu=False, 
                spatial = kwargs.get("spatial", False),
                
        ),        
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            ) 
            
            
        
        else:
            print("Fusion strategy {fusion_method} is not implemented")
            
        
        #Gated Channel Attention
        if self.use_gca:
            self.gca = GatedChannelAttention(fusion_channels, after_relu=True, log_gate=True)
        else:
            self.gca = nn.Identity()
        
        # Fusion MLP
        self.post_fusion_block = FusionBlock(fusion_channels, fusion_channels)

        # Segmentation head (logits)
        self.seg_head = nn.Conv2d(fusion_channels, num_classes, kernel_size=1)
        
        self.seg_head_vhr = nn.Conv2d(vhr_channels, num_classes, kernel_size=1)
        
    def forward(self, vhr_logits, sat_logits):
                
        vhr_feat = self.vhr_proj(vhr_logits)
        
        sat_feat = self.sat_proj(sat_logits)

        fused = self.fusion_layer([vhr_feat, sat_feat])
        
        fused = self.gca(fused)

        fused_feat = self.post_fusion_block(fused)

        seg_logits = self.seg_head(fused_feat)
        seg_logits_vhr = self.seg_head_vhr(vhr_logits)



        return seg_logits, seg_logits_vhr


#----------------------------------------------------
# Feature level fusion strategy, features are fused at the Unet bottleneck
#----------------------------------------------------
class FeatureFusionModule(nn.Module):
    def __init__(self, vhr_channels=16, sat_channels=128, fusion_channels=64, num_classes=4, fusion_method="conv", use_gca=True, w_init= 1.0, **kwargs):
        super(FeatureFusionModule, self).__init__()
        self.w_init = w_init
        self.use_gca = use_gca
        self.fusion_method = fusion_method
        # Project to same depth
        self.vhr_proj = nn.Sequential(
                nn.Conv2d(vhr_channels, fusion_channels, kernel_size=1),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),
        )
        self.sat_proj = nn.Sequential(
                nn.Conv2d(sat_channels, fusion_channels, kernel_size=1),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),
        )
                
        
        
        # Fusion module
        if self.fusion_method=="conv":
            in_channels=fusion_channels*2
                        
            self.fusion_layer = nn.Sequential(
                Concatenate_(),          
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=1,
                    padding=0,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),
            )
            
        elif self.fusion_method=="sum":
            in_channels=fusion_channels
                        
            self.fusion_layer = nn.Sequential(
                Concatenate_(),
                LinearSum_(),          
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            )
            
        elif self.fusion_method=="weighted":
            in_channels=fusion_channels
                        
            self.fusion_layer = nn.Sequential(
                PerChannelSensorWeightedSum(fusion_channels, init=self.w_init),          
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            )
            
        elif self.fusion_method=="mean":
            in_channels=fusion_channels
                             
            self.fusion_layer = nn.Sequential(
                Stacking_(),
                UniformSum_(),        
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            )
        elif self.fusion_method=="gca":
            in_channels=fusion_channels*2
                             
            self.fusion_layer = nn.Sequential(
                Concatenate_(),
                GatedChannelAttention(in_channels, 
                after_relu=False, 
                spatial = kwargs.get("spatial", False),
                
        ),        
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=fusion_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=1, num_channels=fusion_channels),
                nn.ReLU(inplace=True),

            )
            
            
        
        else:
            print("Fusion strategy {fusion_method} is not implemented")
            
        
        #Gated Channel Attention
        if self.use_gca:
            self.gca = GatedChannelAttention(fusion_channels, after_relu=True, log_gate=True)
        else:
            self.gca = nn.Identity()
        
        # Fusion MLP
        self.post_fusion_block = FusionBlock(fusion_channels, fusion_channels)



    def forward(self, vhr_logits, sat_logits):
        attn = None
                
        vhr_feat = self.vhr_proj(vhr_logits)
        
        sat_feat = self.sat_proj(sat_logits)

        fused = self.fusion_layer([vhr_feat, sat_feat])
        
        fused = self.gca(fused)

        fused_feat = fused + self.post_fusion_block(fused)

        return fused_feat, vhr_feat
