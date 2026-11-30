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

from torchmetrics import (
    MetricCollection,
    MeanMetric,
    ConfusionMatrix,
    Accuracy,
    F1Score,
    JaccardIndex,
    Metric,
Precision,
Recall,
CatMetric
)

def read_msk(raster_file, num_classes) -> torch.Tensor:
    if Path(raster_file).exists():
        with rasterio.open(raster_file) as src_msk:
            array = src_msk.read(1)
            array = F.one_hot(torch.as_tensor(array, dtype=torch.long), num_classes=num_classes).permute(2, 0, 1)
        return array
    return None

def downsample_labels_soft(y_vhr: torch.Tensor, kh: int, kw: int, num_classes: int):
    # Dataset / DataLoader workers should stay on CPU.
    if y_vhr.is_cuda:
        y_vhr = y_vhr.cpu()

    if y_vhr.dim() == 3:
        y_vhr = y_vhr.argmax(dim=0)

    y_vhr = y_vhr.to(torch.long).contiguous()

    H, W = y_vhr.shape
    assert H % kh == 0 and W % kw == 0, (H, W, kh, kw)

    blocks = y_vhr.unfold(0, kh, kh).unfold(1, kw, kw)
    blocks = blocks.contiguous().view(H // kh, W // kw, kh * kw)

    counts = torch.zeros(
        (H // kh, W // kw, num_classes),
        device=y_vhr.device,
        dtype=torch.float32,
    )

    for c in range(num_classes):
        counts[..., c] = (blocks == c).sum(dim=-1).float()

    props = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return props.permute(2, 0, 1).contiguous()
    
class MaskPredictionDataset(Dataset):
    def __init__(self, tiles, msk_pth, c_pred_pth, num_classes):
        self.tiles = list(tiles)
        self.msk_pth = Path(msk_pth)
        self.c_pred_pth = Path(c_pred_pth)
        self.num_classes = num_classes

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        tile = self.tiles[idx]

        msk = read_msk(
            self.msk_pth / f"{tile}.tif",
            self.num_classes
        )

        preds = read_msk(
            self.c_pred_pth / f"{tile}.tif",
            self.num_classes
        )

        props = downsample_labels_soft(msk, 50, 50, self.num_classes)

        return msk, preds, props, tile
        
#################### User Input ##########################
pth_out = Path("/results/")
pred_pth = Path("/results/predictions/test_folds")
msk_pth = Path("/data/vhr_dataset/mask/")
met = pd.read_csv("/data/metadata/fold_1.csv")
tile_names = met.tile_name.tolist()
class_names = ["BG", "BB", "CC", "WT"]
model_list = ["vhr_unet","late_lcsw"]
device= "cuda" if torch.cuda.is_available() else "cpu"
num_classes = 4
 
    
multiclass_metrics = MetricCollection(
    {
        "conf_matrix": ConfusionMatrix(num_classes=num_classes, task="multiclass"),
        "Accuracy": Accuracy(
            num_classes=num_classes,
            multidim_average="global",
            average=None,
            ignore_index=None,
            task="multiclass"
        ),
        "F1Score": F1Score(
            num_classes=num_classes,
            multidim_average="global",
            average=None,
            ignore_index=None,
            task="multiclass",
        ),
        "Class_IoU": JaccardIndex(
            num_classes=num_classes,
            average=None,
            ignore_index=None,
            task="multiclass",
        ),
    }
)

IoU= JaccardIndex(
            num_classes=num_classes,
            average=None,
            ignore_index=None,
            task="multiclass",
        )

multiclass_metrics = multiclass_metrics.to(device)
purity = purity.to(device)
IoU = IoU.to(device)

# Compute purity and IoU per class/tile for pixel-purity and bootstrap analysis
for model_name in model_list:
    purity_records = []
    iou_records = []
    tile_records = []
    
    
    c_pred_pth = pred_pth/model_name
    tmp_pth_out = pth_out

    dataset = MaskPredictionDataset(
        tiles=tile_names,
        msk_pth=msk_pth,
        c_pred_pth=c_pred_pth,
        num_classes=num_classes,
    )
    
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    for batch in tqdm(loader):

        msk, preds, prop, tiles = batch
    
        msk = msk.to(device)
        preds = preds.to(device)
        prop = prop.to(device)
    
        preds = torch.argmax(preds, dim=1)
        target_cls = torch.argmax(msk, dim=1)
    
        multiclass_metrics.update(
            preds=preds,
            target=target_cls
        )
    
        pu = torch.where(
            prop > 0,
            prop,
            torch.nan
        ).nanmean(dim=(2, 3))
    

        purity_records.append(pu.cpu())
        tile_records.extend(tiles)
    
        batch_iou = []
    
        for p in range(preds.shape[0]):
    
            IoU.update(
                preds=preds[p],
                target=target_cls[p]
            )
    
            IoU_ = IoU.compute().clone()
    
            # Exclude classes absent in ground truth
            IoU_[torch.isnan(pu[p])] = torch.nan
    
            batch_iou.append(IoU_.cpu())
    
            IoU.reset()

        iou_records.append(torch.stack(batch_iou))
        

    purity_array = torch.cat(purity_records, dim=0).numpy()
    iou_array = torch.cat(iou_records, dim=0).numpy()
    
    purity_df = pd.DataFrame(
        purity_array,
        columns=class_names
    )
    
    iou_df = pd.DataFrame(
        iou_array,
        columns=class_names
    )

    purity_df["tile_name"] = tile_records
    iou_df["tile_name"] = tile_records
    
    purity_df.to_csv(
        tmp_pth_out / f"tile_purity_samples_{model_name}.csv",
        index=False
    )
    
    iou_df.to_csv(
        tmp_pth_out / f"tile_iou_samples_{model_name}.csv",
        index=False
    )
## Compute conf matrix for precision-recall


    
multiclass_metrics = MetricCollection(
    {
        "conf_matrix": ConfusionMatrix(num_classes=num_classes, task="multiclass"),
      
    }
).to(device)
for model_name in model_list:
    for fold in folds:
        sub_met = met[met["fold"]==fold]
        tile_names_fold = sub_met.tile_name.tolist()
        c_pred_pth = pred_pth/model_name
        tmp_pth_out = pth_out
    
        dataset = MaskPredictionDataset(
            tiles=tile_names_fold,
            msk_pth=msk_pth,
            c_pred_pth=c_pred_pth,
            num_classes=num_classes,
        )
        
        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
    
        for batch in tqdm(loader):
    
            msk, preds, prop, tiles = batch
        
            msk = msk.to(device)
            preds = preds.to(device)
            prop = prop.to(device)
        
            preds = torch.argmax(preds, dim=1)
            target_cls = torch.argmax(msk, dim=1)
        
            multiclass_metrics.update(
                preds=preds,
                target=target_cls
            )
        
        metrics = multiclass_metrics.compute()
        multiclass_metrics.reset()
        cm = metrics["conf_matrix"].cpu().numpy()
        mat = pd.DataFrame(cm, index = class_names, columns=class_names)
        mat.to_csv(
                tmp_pth_out / f"cm_{model_name}_{fold}.csv",
                index=False
            )