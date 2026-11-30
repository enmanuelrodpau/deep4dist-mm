import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import pytorch_lightning as pl

import kornia.augmentation as K

import rasterio
from pyproj import Transformer

from pathlib import Path
from typing import List, Optional, Dict, Mapping, Callable, Tuple, Union
import re
import datetime
import numpy as np
import pandas as pd

from datamodule import VhrSenDataset

from utils import read_config, print_config, load_pretrained_weights

from model import *

def save_raster(out_path: str,
                        raster_to_save: np.ndarray,
                        src_transform: rasterio.transform.Affine,
                        src_crs):
    

    profile = {
        "driver": "GTiff",
        "height": raster_to_save.shape[-2],
        "width":  raster_to_save.shape[-1],
        "count":  raster_to_save.shape[0],
        "dtype":  raster_to_save.dtype,
        "crs":    src_crs,
        "transform": src_transform,
        "compress": "deflate"
    }

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(raster_to_save)
        
model_dir = '/model'
model_dir = Path(model_dir)
model_name_list = ["vhr_unet", "late_lcsw"]
folds = list(range(1,6)) 
num_classes = 4
device= "cuda" if torch.cuda.is_available() else "cpu"

model_metrics = []
model_name_list = ['late_conv', 'vhr_unet']
for model_name in model_name_list:
    model_list = []
    for fold in folds:
        if 'vhr_only' in model_name:
            tmp_model_dir = model_dir/f'fold_{fold}' 
        else:
            tmp_model_dir = model_dir/f'fold_{fold}' 
            
        path_config = list((tmp_model_dir/model_name).glob('*.yml'))[0]
        
        config = read_config(path_config.as_posix())
        num_classes = config["num_classes"]
        class_names = list(config["weights_classes"].keys())
    
        pth_model = Path(config["out_folder"])
        
        best_checkpoint = list(pth_model.glob(f"**/*best*"))[0]
    
        if 'vhr_' in config['training_style']:
            model = CreateVhrModel(config)
        elif "galileo_" in config['training_style']:
            model = GalileoLinear(config)
        elif "feature_" in config['training_style']:
            model = FeatureFusionModel(config)
        elif "late_" in config['training_style']:
            model = LateFusionModel(config)

        model = load_pretrained_weights(model, best_checkpoint).to(device)
        model = model.eval()    
                
        config['val_batch_size']=16 if device == "cuda" else 1
        config['num_workers'] = 8 if device == "cuda" else 1
               
        data_module = VhrSenDataset(config)
        data_module.setup("test")
        test_dataloader = data_module.test_dataloader()
        out_dir = Path(f'/results/predictions/{model_name}/')
        out_dir.mkdir(exist_ok=True, parents=True)
        
        
        with torch.no_grad():
            for batch in tqdm(test_dataloader):
                _, _, img_pth, galileo_in, sen_dates, sen_labels,_ = batch.values()
                galileo_in = [x.to(device) for x in galileo_in]
                img = batch['img'].to(device)
                sen_labels = sen_labels.argmax(dim=1).squeeze(0).cpu().numpy()
                sen_dates = sen_dates[-1].to(device)                   
    
                if 'vhr_' in config['training_style']:
                    out = model(img)[...,:500,:500]
                elif "galileo_" in config['training_style']:
                    _, out, _ = model(galileo_in, sen_dates)
                elif "fusion" in config['training_style']:
                    out, _, _ = model(img, galileo_in, sen_dates)
                
                pred = torch.argmax(out, dim=1)
        
                
                for i,pth in enumerate(img_pth):
                    with rasterio.open(pth) as src:
                        src_crs = src.crs
                        src_transform = src.transform
                        src.close()
                    p = pred[i].cpu().unsqueeze(0).numpy()
    
                    if "galileo_" in config['training_style']: 
                        msk = sen_labels
                    
                    save_raster(out_path=(out_dir/pth.split("/")[-1]).as_posix(),
                           raster_to_save=p,
                           src_crs=src_crs,
                           src_transform=src_transform)

