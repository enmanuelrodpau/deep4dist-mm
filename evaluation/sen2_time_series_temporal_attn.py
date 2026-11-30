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
    config["return_attn"] = True
    
    data_module = VhrSenDataset(config=config)
    data_module.setup("test")
    loader = data_module.test_dataloader()

    for batch in tqdm(loader):
        img = batch['img']
        galileo_input = batch["galileo_input"]
        dates = batch["sen_dates"]
        with torch.no_grad():
            _ = model(img, galileo_input, None)
        attn = model.sat_model.attn.detach().cpu().clone()
        attn_up = F.interpolate(attn.permute(0,3,1,2), scale_factor = config['patch_size'], mode="bilinear", align_corners=False)
        msk = batch["sen_labels"]
        BG_msk = torch.where(msk[:,0,...] > 0, 1, torch.nan).unsqueeze(1)
        BB_msk = torch.where(msk[:,1,...] > 0, 1, torch.nan).unsqueeze(1)
        CC_msk = torch.where(msk[:,2,...] > 0, 1, torch.nan).unsqueeze(1)
        WT_msk = torch.where(msk[:,3,...] > 0, 1, torch.nan).unsqueeze(1)
        attn_BG = torch.nanmean(attn_up * BG_msk, dim=(2, 3)).detach().cpu()
        attn_BB = torch.nanmean(attn_up * BB_msk, dim=(2, 3)).detach().cpu()
        attn_CC = torch.nanmean(attn_up * CC_msk, dim=(2, 3)).detach().cpu()
        attn_WT = torch.nanmean(attn_up * WT_msk, dim=(2, 3)).detach().cpu()
        ts = galileo_input[0].permute(0,3,1,2,4)
        BG_st = torch.nanmean(ts * BG_msk.unsqueeze(-1), dim=(2, 3)).cpu()
        BB_st = torch.nanmean(ts * BB_msk.unsqueeze(-1), dim=(2, 3)).cpu()
        CC_st = torch.nanmean(ts * CC_msk.unsqueeze(-1), dim=(2, 3)).cpu()
        WT_st = torch.nanmean(ts * WT_msk.unsqueeze(-1), dim=(2, 3)).cpu()
        
        tile_list = batch["img_pth"]
        tile_list = [x.split("/")[-1].replace(".tif", "") for x in  tile_list ]
        date_list =  batch["sen_dates"]
        
        
        data = date_list[0]
        df = pd.DataFrame(
            dict(enumerate(zip(*data), start=1))
        )
    
        for b in range(len(tile_list)):
            
            d_dates = df.iloc[:, b].values
            interpolation_ = pd.read_csv(f"/data/sen2/{tile_list[b]}/interpolation_.txt")    
            interpolation_ = interpolation_.astype({"date": "str"})
            interpolation_ = interpolation_[interpolation_['date'].isin(d_dates)]["interpolated"].tolist()
            row = {
                "tile_name" : [tile_list[b]] *CC_st.shape[1],
                "BG_attn": attn_BG[b],
                "BB_attn": attn_BB[b],
                "CC_attn": attn_CC[b],
                "WT_attn": attn_WT[b],
                "interpolated": interpolation_,
                "dates": d_dates,
                
            }
            
            pd.DataFrame(row).to_csv(f"{out_pth}/{tile_list[b]}.csv")