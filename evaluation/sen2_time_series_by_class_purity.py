import torch
import pytorch_lightning as pl

import rasterio
from pyproj import Transformer

from pathlib import Path
import numpy as np
import pandas as pd

from datamodule import VhrSenDataset

from utils import read_config, print_config, load_pretrained_weights

from model import *
from tqdm import tqdm

###### User input 
pth_out = Path("/results/ts_purity")
pth_out.mkdir(parents = True, exist_ok=True)
device= "cuda" if torch.cuda.is_available() else "cpu"
folds = list(range(1,6))

for fold in folds:
    out_pth = pth_out#/f"fold_{fold}"
    out_pth.mkdir(parents = True, exist_ok = True)
    
    ckpt_dirs = Path(f"/model/fold_{fold}/late_lcsw/version_0")
    rows = []
    ckpt_path = list(ckpt_dirs.glob("*best*"))[0]
    config_pth = list(ckpt_dirs.glob("*config*"))[0]
    config = read_config(config_pth)
    config["return_attn"] = True
    config['val_batch_size']= 1
    config['num_workers'] = 8 if device == "cuda" else 1
    
    data_module = VhrSenDataset(config=config)
    data_module.setup("test")
    loader = data_module.test_dataloader()

    for batch in tqdm(loader):
        img = batch['img']
        galileo_input = batch["galileo_input"]
        dates = batch["sen_dates"]
        
        msk = batch["sen_labels"]

        BG_pur = torch.where(msk[:,0,...] > 0, msk[:,0,...], torch.nan).unsqueeze(1)
        BB_pur = torch.where(msk[:,1,...] > 0, msk[:,1,...], torch.nan).unsqueeze(1)
        CC_pur = torch.where(msk[:,2,...] > 0, msk[:,2,...], torch.nan).unsqueeze(1)
        WT_pur = torch.where(msk[:,3,...] > 0, msk[:,3,...], torch.nan).unsqueeze(1)
        
        BG_msk = torch.where(msk[:,0,...] > 0, 1, torch.nan).unsqueeze(1)
        BB_msk = torch.where(msk[:,1,...] > 0, 1, torch.nan).unsqueeze(1)
        CC_msk = torch.where(msk[:,2,...] > 0, 1, torch.nan).unsqueeze(1)
        WT_msk = torch.where(msk[:,3,...] > 0, 1, torch.nan).unsqueeze(1)
        
        ts = galileo_input[0].permute(0,3,1,2,4)
        BG_st_masked = ts * BG_msk.unsqueeze(-1)
        BB_st_masked = ts * BB_msk.unsqueeze(-1)
        CC_st_masked = ts * CC_msk.unsqueeze(-1)
        WT_st_masked = ts * WT_msk.unsqueeze(-1)
        
        BG_flat = BG_st_masked.flatten(start_dim=2, end_dim=3)
        BB_flat = BB_st_masked.flatten(start_dim=2, end_dim=3)
        CC_flat = CC_st_masked.flatten(start_dim=2, end_dim=3)
        WT_flat = WT_st_masked.flatten(start_dim=2, end_dim=3)
        
        tile_list = batch["img_pth"]
        tile_list = [x.split("/")[-1].replace(".tif", "") for x in  tile_list ]
        date_list =  batch["sen_dates"]
        
        BG_msk = torch.where(msk[:,0,...] > 0, 1, torch.nan).unsqueeze(1)
        BB_msk = torch.where(msk[:,1,...] > 0, 1, torch.nan).unsqueeze(1)
        CC_msk = torch.where(msk[:,2,...] > 0, 1, torch.nan).unsqueeze(1)
        WT_msk = torch.where(msk[:,3,...] > 0, 1, torch.nan).unsqueeze(1)
        
        BG_msk_flat_npy = BG_pur.flatten(start_dim=2, end_dim=3).squeeze((0,1)).cpu().numpy()
        BB_msk_flat_npy = BB_pur.flatten(start_dim=2, end_dim=3).squeeze((0,1)).cpu().numpy()
        CC_msk_flat_npy = CC_pur.flatten(start_dim=2, end_dim=3).squeeze((0,1)).cpu().numpy()
        WT_msk_flat_npy = WT_pur.flatten(start_dim=2, end_dim=3).squeeze((0,1)).cpu().numpy()
        
        BG_flat_npy = BG_flat[...,-1].permute(0,2,1).contiguous().squeeze(0).cpu().numpy()
        BB_flat_npy = BB_flat[...,-1].permute(0,2,1).contiguous().squeeze(0).cpu().numpy()
        CC_flat_npy = CC_flat[...,-1].permute(0,2,1).contiguous().squeeze(0).cpu().numpy()
        WT_flat_npy = WT_flat[...,-1].permute(0,2,1).contiguous().squeeze(0).cpu().numpy()
        
        df_BG = pd.DataFrame(BG_flat_npy)
        df_BB = pd.DataFrame(BB_flat_npy)
        df_CC = pd.DataFrame(CC_flat_npy)
        df_WT = pd.DataFrame(WT_flat_npy)
        
        df_BG[["purity"]] = BG_msk_flat_npy[0]
        df_BB[["purity"]] = BB_msk_flat_npy[0]
        df_CC[["purity"]] = CC_msk_flat_npy[0]
        df_WT[["purity"]] = WT_msk_flat_npy[0]
        
        df_BG[["class"]] = "BG"
        df_BB[["class"]] = "BB"
        df_CC[["class"]] = "CC"
        df_WT[["class"]] = "WT"
        df = pd.concat([df_BG, df_BB, df_CC, df_WT])
        df.to_csv(f"{out_pth}/{tile_list[0]}.csv")