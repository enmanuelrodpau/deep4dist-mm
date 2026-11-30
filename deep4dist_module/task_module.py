"""
PyTorch Lightning training tasks for:
1) End-to-end fusion training (VHR + Galileo SAT) with deep supervision losses.
2) Fine-tuning Galileo alone (satellite-only segmentation).
3) Training VHR UNet alone.

This module focuses on training orchestration:
- optimizer parameter grouping by submodule (vhr / sat / fusion / other)
- scheduler selection (ReduceLROnPlateau vs cosine+warmup)
- loss definitions for each branch
- metric tracking + logging via torchmetrics
- optional "run test on val end" evaluation loops
- CSV export of computed metrics per epoch
"""

import os
import csv
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union, Protocol
from dataclasses import dataclass
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from itertools import islice
from monai.losses import DiceCELoss

import pytorch_lightning as pl
from pytorch_lightning.utilities.rank_zero import rank_zero_only

#from transformers import get_cosine_schedule_with_warmup

from torchmetrics import (
    MetricCollection,
    MeanMetric,
    ConfusionMatrix,
    Accuracy,
    F1Score,
    JaccardIndex,
    Metric,
)
from torchmetrics.classification import (
    BinaryJaccardIndex,
    BinaryAccuracy,
    BinaryF1Score,
    ConfusionMatrix as BinaryConfusionMatrix,  # note: name collision w/ multiclass ConfusionMatrix
)

#from torchmetrics.regression import KLDivergence, MeanAbsoluteError
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError

from model import (
    LateFusionModel,
    GalileoLinear,
    CreateVhrModel,
    FeatureFusionModel,
    FeatureFusionModelSeparateDecoder,
    
)

#-------------------------------------------------
# Helper functions
#-------------------------------------------------
def downsample_labels_soft(y_vhr: torch.Tensor, kh: int, kw: int, num_classes: int = 4, eps: float = 1e-8):
    if y_vhr.dim() == 4:           # (B,C,H,W) one-hot/prob -> hard labels
        y_vhr = y_vhr.argmax(dim=1)

    B, H, W = y_vhr.shape
    assert H % kh == 0 and W % kw == 0

    blocks = y_vhr.unfold(1, kh, kh).unfold(2, kw, kw)                  # (B, h, w, kh, kw)
    blocks = blocks.contiguous().view(B, H//kh, W//kw, kh*kw)           # (B, h, w, kh*kw)

    counts = torch.zeros((B, H//kh, W//kw, num_classes),
                         device=y_vhr.device, dtype=torch.float32)     # float!

    for c in range(num_classes):
        counts[..., c] = (blocks == c).sum(dim=-1).float()

    denom = counts.sum(dim=-1, keepdim=True).clamp_min(eps)            # (B,h,w,1)
    props = counts / denom                                             # (B,h,w,C)

    props = props.permute(0, 3, 1, 2).contiguous()                     # (B,C,h,w)
    return props

class SoftJaccardIndexPerClass(Metric):
    """
    Soft analogue of:
      JaccardIndex(task="multiclass", num_classes=C, average=None)

    Expects:
      p: (B,C,H,W) probabilities
      q: (B,C,H,W) one-hot or soft targets

    Returns:
      soft_iou_c: (C,)
    """
    full_state_update = False

    def __init__(self, num_classes: int, eps: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps

        self.add_state("inter", default=torch.zeros(num_classes), dist_reduce_fx="sum")
        self.add_state("psum", default=torch.zeros(num_classes), dist_reduce_fx="sum")
        self.add_state("qsum", default=torch.zeros(num_classes), dist_reduce_fx="sum")

    def update(self, p: torch.Tensor, q: torch.Tensor):
        assert p.shape == q.shape, f"Shape mismatch: p {p.shape} vs q {q.shape}"

        p = p.detach().float()
        q = q.detach().float()

        dims = (0, 2, 3)

        self.inter += (p * q).sum(dims)
        self.psum += p.sum(dims)
        self.qsum += q.sum(dims)

    def compute(self):
        union = self.psum + self.qsum - self.inter
        return (self.inter + self.eps) / (union + self.eps)
        
class SoftDicePerClass(Metric):
    """
    Accumulates soft Dice numerator/denominator per class over updates.

    Expects:
      p: (B,C,H,W) probabilities (sum over C = 1)
      q: (B,C,H,W) soft targets (sum over C = 1) or one-hot
    Returns:
      dice_c: (C,)
    """
    full_state_update = False

    def __init__(self, num_classes: int, eps: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps
        self.add_state("inter", default=torch.zeros(num_classes), dist_reduce_fx="sum")
        self.add_state("psum", default=torch.zeros(num_classes), dist_reduce_fx="sum")
        self.add_state("qsum", default=torch.zeros(num_classes), dist_reduce_fx="sum")

    def update(self, p: torch.Tensor, q: torch.Tensor):
        # p,q: (B,C,H,W)
        p = p.detach().float()
        q = q.detach().float()

        dims = (0, 2, 3)
        self.inter += (p * q).sum(dims)      # (C,)
        self.psum  += p.sum(dims)            # (C,)
        self.qsum  += q.sum(dims)            # (C,)

    def compute(self):
        den = self.psum + self.qsum
        dice = (2.0 * self.inter + self.eps) / (den + self.eps)  # (C,)
        return dice

class LoggerHost(Protocol):
    # minimal interface your LightningModule already has
    custom_f1_weights: torch.Tensor

    def log(self, name: str, value: float, **kwargs) -> None: ...
    def log_dict(self, dictionary: Dict[str, float], **kwargs) -> None: ...


@dataclass
class MetricsPlugin:
    """Reusable metrics/logging helpers. Attach to any LightningModule-like host."""
    host: LoggerHost

    @staticmethod
    def safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        z = torch.zeros_like(num, dtype=torch.float32)
        mask = den != 0
        z[mask] = (num[mask] / den[mask]).to(z.dtype)
        return z

    @staticmethod
    def stageify(stage: str, name: str) -> str:
        return f"{stage}_{name}"

    @staticmethod
    def to_float(x: Any) -> float:
        if isinstance(x, torch.Tensor):
            if x.numel() == 1:
                return float(x.item())
        if isinstance(x, (int, float)):
            return float(x)
        if hasattr(x, "item"):
            return float(x.item())
        raise TypeError(f"Can't convert {type(x)} to float")

    def flatten_metric_output(
        self,
        *,
        stage: str,
        out: Union[Dict[str, Any], torch.Tensor, float, int],
        class_names: Sequence[str],
    ) -> Dict[str, float]:
        metrics_dict: Dict[str, float] = {}
        num_classes = len(class_names)

        if isinstance(out, dict):
            items = list(out.items())
        else:
            items = [("value", out)]

        found_conf_matrix = None

        for raw_key, val in items:
            key = str(raw_key).replace(f"{stage}_", "")

            if isinstance(val, (int, float)):
                metrics_dict[self.stageify(stage, key)] = self.to_float(val)
                continue

            if isinstance(val, torch.Tensor):
                t = val.detach().float()

                if t.ndim == 0 or (t.ndim == 1 and t.numel() == 1):
                    metrics_dict[self.stageify(stage, key)] = self.to_float(t)
                    continue

                if t.ndim == 1 and t.numel() == num_classes:
                    metrics_dict[self.stageify(stage, f"mean_{key}")] = self.to_float(t.mean())
                    for i, cls in enumerate(class_names):
                        metrics_dict[self.stageify(stage, f"{key}_{cls}")] = self.to_float(t[i])
                    continue

                if t.ndim == 2 and t.shape[0] == t.shape[1] and t.shape[0] == num_classes:
                    found_conf_matrix = t
                    continue

                metrics_dict[self.stageify(stage, f"{key}_mean")] = self.to_float(t.mean())
                continue

            if isinstance(val, dict):
                metrics_dict.update(
                    self.flatten_metric_output(stage=stage, out=val, class_names=class_names)
                )
                continue

            try:
                metrics_dict[self.stageify(stage, key)] = self.to_float(val)
            except Exception:
                pass

        if found_conf_matrix is not None:
            cm = found_conf_matrix
            tp = torch.diag(cm)
            fn = cm.sum(dim=1) - tp
            fp = cm.sum(dim=0) - tp

            oa = torch.sum(tp) / torch.sum(cm).clamp_min(1e-8)
            metrics_dict[self.stageify(stage, "overall_acc")] = self.to_float(oa)

            omission = self.safe_div(fn, tp + fn)
            commission = self.safe_div(fp, tp + fp)

            metrics_dict[self.stageify(stage, "mean_omission")] = self.to_float(omission.mean())
            metrics_dict[self.stageify(stage, "mean_commission")] = self.to_float(commission.mean())

            for i, cls in enumerate(class_names):
                metrics_dict[self.stageify(stage, f"omission_{cls}")] = self.to_float(omission[i])
                metrics_dict[self.stageify(stage, f"commission_{cls}")] = self.to_float(
                    commission[i]
                )

        return metrics_dict

    def compute_log_metrics(
        self,
        *,
        stage: str,
        loss_metric: Optional[MeanMetric] = None,
        metrics_obj: Union[Metric, MetricCollection, None] = None,
        class_names: Sequence[str] = (),
        sync_dist: bool = True,
    ) -> Dict[str, float]:
        stage = stage.lower()
        metrics_dict: Dict[str, float] = {}

        if loss_metric is not None:
            metrics_dict[f"{stage}_loss"] = self.to_float(loss_metric.compute())

        raw_out = metrics_obj.compute() if metrics_obj is not None else {}

        # weighted F1
        if isinstance(raw_out, dict) and f"F1Score" in raw_out:
            f1_vec = raw_out["F1Score"].detach().float()
            w = self.host.custom_f1_weights.to(f1_vec.device, f1_vec.dtype)
            w = w / w.sum().clamp_min(1e-8)
            custom_f1 = (w * f1_vec).sum()
            self.host.log(
                f"{stage}_wF1Score",
                self.to_float(custom_f1),
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=sync_dist,
            )

        # weighted Dice
        if isinstance(raw_out, dict) and f"SoftDice" in raw_out:
            dice_c = raw_out["SoftDice"].detach().float()
            w = self.host.custom_f1_weights.to(dice_c.device, dice_c.dtype)
            w = w / w.sum().clamp_min(1e-8)
            dice_w = (w * dice_c).sum()
            metrics_dict[f"{stage}_wSoftDice"] = self.to_float(dice_w)

        metrics_dict.update(
            self.flatten_metric_output(stage=stage, out=raw_out, class_names=class_names)
        )

        self.host.log_dict(metrics_dict, sync_dist=sync_dist, on_epoch=True, logger=True)

        if loss_metric is not None:
            loss_metric.reset()
        if metrics_obj is not None:
            metrics_obj.reset()

        return metrics_dict

@rank_zero_only
def metrics_to_csv(metrics_dict: dict, csv_path: str):
    # NOTE: original indentation was wrong; fixed.
    csv_path = Path(csv_path)
    file_exists = csv_path.exists()

    with open(csv_path.as_posix(), "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_dict.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(metrics_dict)

def freeze_bn(m):
    if isinstance(m, nn.modules.batchnorm._BatchNorm):
        m.eval()

   
def no_weight_decay(name: str) -> bool:
    return (
        name.endswith(".bias")
        or ".norm" in name
        or name.endswith(".alpha")
        or name.endswith(".beta")
        or name.endswith(".gamma")
    )


# ----------------------------------------------------
# PL task module: end-to-end VHR+Galileo fusion training
# ----------------------------------------------------
class VhrSatLateFusionNet(pl.LightningModule):
    """
    Train the end-to-end fusion model with deep supervision.

    Outputs from model.forward()
    ----------------------------
    fused_logits, vhr_logits, sat_logits

    Losses
    ------
    - fused branch: DiceCE (multiclass)
    - vhr branch:   DiceCE (multiclass)
    - sat branch:   BCEWithLogits (binary sat) OR weighted soft CE (multiclass sat)

    Total loss (hard-coded weights)
    -------------------------------
    total = 0.50 * fused_hr + 0.40 * vhr_hr + 0.10 * sat + 0.05 * fused_lr

    Metrics
    -------
    Uses torchmetrics MetricCollection for:
    - multiclass: confusion matrix, accuracy, F1, per-class IoU
    - plus soft metrics (SoftDice, L1, MSE) for sat/fused_lr comparisons

    Also supports writing per-epoch metrics to CSV.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters(ignore=['model', 
                                          'criterion_vhr', 
                                          'criterion_fused',
                                          'criterion_sat',
                                          'criterion_fused_LR'])

        # Infer which Galileo backbone is being used from sat_weights_path folder name.
        # This controls feature dimensions and (for 'base') reduces batch size + uses grad accumulation.
        self.config["galileo_backbone"] = Path(self.config["sat_weights_path"]).parts[-1]

        if self.config["galileo_backbone"] == "nano":
            self.config["in_dim"] = self.config["head_input_dim"] = 128

        elif self.config["galileo_backbone"] == "tiny":
            self.config["in_dim"] = self.config["head_input_dim"] = 192

        elif self.config["galileo_backbone"] == "base":
            # Base backbone uses higher dim; also shrink batch size and accumulate grads
            self.config["in_dim"] = 768
            ori_bs = int(self.config["batch_size"])
            self.config["head_input_dim"] = int(self.config["in_dim"])
            self.config["batch_size"] = max(1, int(ori_bs / 4))
            self.config["accumulate_grad_batches"] = max(
                1, int(round(ori_bs / self.config["batch_size"]))
            )

        else:
            raise ValueError(f'Galileo backbone {self.config["galileo_backbone"]} not available')

        # --------------------------
        # Model definition
        # --------------------------
        self.model = LateFusionModel(self.config)
        
        # --------------------------
        # Optimizer parameter groups
        # --------------------------
        # Split params by name: anything containing "vhr", "sat", "fusion", otherwise "other".
        
        weight_decay = float(self.config.get("weight_decay", 1e-4))
        vhr_lr = float(self.config.get("vhr_lr", 6e-4))
        sat_lr = float(self.config.get("sat_lr", 6e-4))
        fusion_lr = float(self.config.get("fusion_lr", 1e-3))
        gca_lr = float(self.config.get("gca_lr", 3e-4))
        
        other_lr = float(self.config.get("lr", 1e-3))

        vhr_decay, vhr_no_decay = [], []
        gca_decay, gca_no_decay=[], []
        sat_decay, sat_no_decay = [], []
        fusion_decay, fusion_no_decay = [], []
        other_decay, other_no_decay = [], []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            # pick the LR bucket first (your logic)
            if "vhr" in name:
                decay_bucket, no_decay_bucket = vhr_decay, vhr_no_decay
            elif name.endswith((".alpha", ".beta", ".gamma")):
                decay_bucket, no_decay_bucket = gca_decay, gca_no_decay
            elif "sat" in name:
                decay_bucket, no_decay_bucket = sat_decay, sat_no_decay
            elif "fusion" in name:
                decay_bucket, no_decay_bucket = fusion_decay, fusion_no_decay
            else:
                decay_bucket, no_decay_bucket = other_decay, other_no_decay
                
            if no_weight_decay(name):
                no_decay_bucket.append(param)
            else:
                decay_bucket.append(param)

        param_groups = [
            {"params": vhr_decay,   "lr": vhr_lr,   "weight_decay": weight_decay},
            {"params": vhr_no_decay,"lr": vhr_lr,   "weight_decay": 0.0},

            {"params": sat_decay,   "lr": sat_lr,   "weight_decay": weight_decay},
            {"params": sat_no_decay,"lr": sat_lr,   "weight_decay": 0.0},

            {"params": fusion_decay,   "lr": fusion_lr, "weight_decay": weight_decay},
            {"params": fusion_no_decay,"lr": fusion_lr, "weight_decay": 0.0},
            
            {"params": gca_decay,   "lr": gca_lr, "weight_decay": weight_decay},
            {"params": gca_no_decay,"lr": gca_lr, "weight_decay": 0.0},

            {"params": other_decay,   "lr": other_lr,     "weight_decay": weight_decay},
            {"params": other_no_decay,"lr": other_lr,     "weight_decay": 0.0},
        ]

        param_groups = [g for g in param_groups if len(g["params"]) > 0]

        self.optimizer = torch.optim.AdamW(param_groups)

        # --------------------------
        # LR Scheduler
        # --------------------------
        
        # - 'RLOP': ReduceLROnPlateau, stepped each epoch by monitored metric.
        
        if self.config["lr_scheduler"] == "RLOP":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=str(self.config["mode"]),
                factor=float(self.config["factor"]),
                patience=int(self.config["patience"]),
            )
        else:
            self.scheduler = None

        # --------------------------
        # Loss functions
        # --------------------------
        # Class weights come from config['weights_classes'] mapping:

        with torch.no_grad():
            self.class_weights = torch.FloatTensor(
                np.array(list(self.config["weights_classes"].values()))[:, 0]
            )

        # fused + vhr branches are always multiclass DiceCE (with class weights)
        self.criterion_fused = DiceCELoss(
            softmax=True,
            reduction="mean",
            include_background=bool(self.config["include_background"]),
            weight=self.class_weights,
            lambda_dice=0.5,
            lambda_ce=1.0,
        )
        self.criterion_vhr = DiceCELoss(
            softmax=True,
            reduction="mean",
            include_background=bool(self.config["include_background"]),
            weight=self.class_weights,
            lambda_dice=0.5,
            lambda_ce=1.0,
        )

        # satellite branch can be binary or multiclass depending on config["sat_classes"]
        if int(self.config["sat_classes"]) == 1:
            # For binary segmentation, use BCEWithLogitsLoss
            # pos_weight biases the positive class (DI) vs background.
            self.criterion_sat = nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor([2.0]))
        else:
            self.criterion_sat = nn.CrossEntropyLoss(weight=self.class_weights, reduction="none") 
            

        # --------------------------
        # Class / label info
        # --------------------------
        self.num_classes = int(self.config["num_classes"])
        self.class_names = list(self.config["weights_classes"].keys())
        self.sat_classes = ["BG", "DI"] if int(self.config["sat_classes"]) == 1 else self.class_names

        name_to_w = {"BG": 0.25, "BB": 0.25, "CC": 0.30, "WT": 0.20}
        self.custom_f1_weights = torch.tensor(
            [name_to_w[n] for n in self.class_names], dtype=torch.float32
        )

        # --------------------------
        # Metric collections
        # --------------------------
        multiclass_metrics = MetricCollection(
            {
                "conf_matrix": ConfusionMatrix(num_classes=self.num_classes, task="multiclass"),
                "Accuracy": Accuracy(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "F1Score": F1Score(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "Class_IoU": JaccardIndex(
                    num_classes=self.num_classes,
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
            }
        )

        soft_metrics = MetricCollection(
            {
                "SoftDice": SoftDicePerClass(num_classes=self.num_classes),
            }
        )

        all_losses = MetricCollection(
            {
                "total_loss": MeanMetric(),
                "fused_vhr_loss": MeanMetric(),
                "vhr_loss": MeanMetric(),
                "sat_loss": MeanMetric(),

            }
        )
        
        self.train_purity = MetricCollection(
                {
                    "BG": MeanMetric(),
                    "BB":  MeanMetric(),
                    "CC":  MeanMetric(),
                    "WT":  MeanMetric(),

                },
                prefix="purity_",
            )
        
        if self.config["use_gated_attn"]:
            self.train_gca = MetricCollection(
                {
                    "mean": MeanMetric(),
                    "std":  MeanMetric(),
                    "min":  MeanMetric(),
                    "max":  MeanMetric(),
                    "sat_hi_frac": MeanMetric(),
                    "sat_lo_frac": MeanMetric(),
                },
                prefix="gca_",
            )


        if self.config["fusion_method"] == "weighted":
            self.train_channel_w = MetricCollection(
                {
                    "mean": MeanMetric(),
                    "std":  MeanMetric(),
                    "min":  MeanMetric(),
                    "max":  MeanMetric(),
                },
                prefix="channel_w_",
            )

        binary_metrics = MetricCollection(
            {
                "conf_matrix": ConfusionMatrix(task="binary", num_classes=2),
                "Accuracy": BinaryAccuracy(threshold=float(self.config["prob_tresh"]), ignore_index=None),
                "F1Score": BinaryF1Score(threshold=float(self.config["prob_tresh"]), ignore_index=None),
                "Class_IoU": BinaryJaccardIndex(threshold=float(self.config["prob_tresh"]), ignore_index=None),
            }
        )

        # Train metrics (separate collections for each branch)
        self.train_fused_hr_metrics = multiclass_metrics.clone()
        self.train_vhr_metrics = multiclass_metrics.clone()
        self.train_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )
        self.train_all_losses = all_losses.clone()

        # Val metrics
        self.val_all_losses = all_losses.clone()
        self.val_fused_hr_metrics = multiclass_metrics.clone()
        self.val_vhr_metrics = multiclass_metrics.clone()
        self.val_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )

        # Test metrics
        self.test_fused_hr_metrics = multiclass_metrics.clone()
        self.test_vhr_metrics = multiclass_metrics.clone()
        self.test_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )

        # Soft metrics
        self.train_sat_soft_metrics = soft_metrics.clone()
        self.val_sat_soft_metrics = soft_metrics.clone()
        self.test_sat_soft_metrics = soft_metrics.clone()

        self.train_fused_sat_soft_metrics = soft_metrics.clone()
        self.val_fused_sat_soft_metrics = soft_metrics.clone()
        self.test_fused_sat_soft_metrics = soft_metrics.clone()

        self.metrics = MetricsPlugin(host=self)

    # -----------------
    # Lightning hooks
    # -----------------

    def step(self, batch):
        """
        Shared logic for train/val/test steps.

        Expects batch keys
        ------------------
        - img:            VHR input tensor
        - msk:            one-hot target mask [B, C, H, W]
        - galileo_input:  list/tuple of tensors for Galileo encoder
        - sen_dates:      auxiliary dates tensor (passed to sat model)
        - sen_labels:     sat targets:
                          * if sat_classes==1: (B,1,Ht,Wt) or (B,Ht,Wt)
                          * else: one-hot/soft (B,C,Ht,Wt)
        - img_pth:        paths (unused here)

        Returns
        -------
        total_loss,
        loss_vhr_HR, loss_fused_HR, loss_sat, #loss_fuse_LR,
        preds_fused, preds_vhr, preds_sat, p_fused_sat,
        targets(one-hot), sen_label
        """
        img = batch["img"]
        targets = batch["msk"]
        galileo_in = batch["galileo_input"]
        dates = batch["sen_dates"]
        sen_label = batch["sen_labels"]
        self.current_paths = batch.get("img_pth", None)  # currently unused

        # Forward through fusion model -> logits for each branch
        logits_fused, logits_vhr, logits_sat = self.model(img, galileo_in, dates)

        # Branch losses (HR)
        loss_fused_HR = self.criterion_fused(logits_fused, targets)
        loss_vhr_HR = self.criterion_vhr(logits_vhr, targets)

        # Satellite branch (binary or multiclass)
        if int(self.config["sat_classes"]) == 1:
            sen_t = sen_label.float()
            if sen_t.dim() == 3:  # (B,Ht,Wt) -> (B,1,Ht,Wt)
                sen_t = sen_t.unsqueeze(1)
            loss_sat = self.criterion_sat(logits_sat, sen_t)

            with torch.no_grad():
                preds_sat = (torch.sigmoid(logits_sat) >= float(self.config["prob_tresh"])).float()
                p_fused_sat = None  

        else:
            # Multiclass: need probs and soft CE targets
            with torch.no_grad():
                p_sat = torch.softmax(logits_sat, dim=1)     # (B,C,Ht,Wt)
                preds_sat = torch.argmax(p_sat, dim=1)       # (B,Ht,Wt)

            # main sat loss (soft CE)
            loss_sat = self.criterion_sat(logits_sat, sen_label).mean() 

            # downscaled fused soft predictions to sat grid (consistency regularizer)
            with torch.no_grad():
                p_fused_hr = torch.softmax(logits_fused, dim=1)  # (B,C,H,W)


            kh = int(self.config.get("vhr_to_sat_kh", 50))
            kw = int(self.config.get("vhr_to_sat_kw", 50))
            p_fused_sat = downsample_labels_soft(p_fused_hr, kh, kw, num_classes =self.num_classes)  # (B,C,Ht,Wt)

            
        # Predictions for multiclass metrics (HR)
        with torch.no_grad():
            preds_fused = torch.argmax(logits_fused, dim=1)
            preds_vhr = torch.argmax(logits_vhr, dim=1)

        E = self.trainer.max_epochs
        e = self.current_epoch
        p = e / max(E - 1, 1)  # 0 -> 1

        w_vhr = (1 - p) * 0.30 + p * 0.10
        w_sat = (1 - p) * 0.70 + p * 0.20
        w_lr  = (1 - p) * 0.05 + p * 0.00

        total_loss = (
            loss_fused_HR
            + w_vhr * loss_vhr_HR
            + w_sat * loss_sat
        )
        

        return (
            # Losses
            total_loss,
            loss_vhr_HR,
            loss_fused_HR,
            loss_sat,
            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        )
        
    def on_train_start(self):
        self.model.apply(freeze_bn)

    def training_step(self, batch, batch_idx):
        (
            # Losses
            total_loss,
            loss_vhr_HR,
            loss_fused_HR,
            loss_sat,
            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()

        # Loss meters
        self.train_all_losses["total_loss"].update(total_loss)
        self.train_all_losses["fused_vhr_loss"].update(loss_fused_HR)
        self.train_all_losses["vhr_loss"].update(loss_vhr_HR)
        self.train_all_losses["sat_loss"].update(loss_sat)

        # HR metrics
        self.train_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        self.train_fused_hr_metrics.update(preds=preds_fused, target=target_cls)

        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()
            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.train_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.train_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.train_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)

            # Fused LR soft comparisons
            if p_fused_sat is not None:
                p_fused_sat_flat = p_fused_sat.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
                self.train_fused_sat_soft_metrics["SoftDice"].update(p_fused_sat, sen_label)
                
        gca = self.model.fusion_block.gca
        if getattr(gca, "last_gate_stats", None) is not None:
            for met in ["mean", "std", "min", "max", "sat_hi_frac", "sat_lo_frac"]:
                self.train_gca[f"gca_{met}"].update(gca.last_gate_stats[met])
               
                
        last_w = self.model.fusion_block.fusion_layer[0].last_w_stats if self.config["fusion_method"] == "weighted" else None
        if last_w is not None:
            for met in ["mean", "std", "min", "max"]:
                self.train_channel_w[f"channel_w_{met}"].update(last_w[met])
        
        purity = sen_label.mean(dim=(2,3))
        for dis,ind in zip(self.class_names, range(len(self.class_names))):
            self.train_purity[dis].update(purity[:,ind])


        return {
            "loss": total_loss
        }

    def on_train_epoch_end(self):
        # Compute + log + export metrics at end of training epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="train",
            loss_metric=None,
            metrics_obj=self.train_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/train_losses.csv")

        # HR branches
        for obj, fname in [
            (self.train_fused_hr_metrics, "train_fused_hr"),
            (self.train_vhr_metrics, "train_vhr"),
            (self.train_sat_metrics, "train_sat"),
            (self.train_sat_soft_metrics, "train_sat_soft"),
            (self.train_fused_sat_soft_metrics, "train_fused_sat_soft"),
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")
            
        if self.config["use_gated_attn"]:    
            d = self.metrics.compute_log_metrics(stage="train", metrics_obj=self.train_gca, class_names=self.class_names)
            
        if self.config["fusion_method"] == "weighted":
            d = self.metrics.compute_log_metrics(stage="train", metrics_obj=self.train_channel_w, class_names=self.class_names)
            
        d = self.metrics.compute_log_metrics(stage="train", metrics_obj=self.train_purity, class_names=self.class_names)

    def validation_step(self, batch, batch_idx):
        (
            # Losses
            total_loss,
            loss_vhr_HR,
            loss_fused_HR,
            loss_sat,
            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()

        # Loss meters
        self.val_all_losses["total_loss"].update(total_loss)
        self.val_all_losses["fused_vhr_loss"].update(loss_fused_HR)
        self.val_all_losses["vhr_loss"].update(loss_vhr_HR)
        self.val_all_losses["sat_loss"].update(loss_sat)

        # HR metrics
        self.val_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        self.val_fused_hr_metrics.update(preds=preds_fused, target=target_cls)

        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()
            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.val_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.val_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.val_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)

            # Fused LR soft comparisons
            if p_fused_sat is not None:
                p_fused_sat_flat = p_fused_sat.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
                self.val_fused_sat_soft_metrics["SoftDice"].update(p_fused_sat, sen_label)


        return {
            "loss": total_loss
        }

    def on_validation_epoch_end(self):
        # Compute + log + export metrics at end of valing epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="val",
            loss_metric=None,
            metrics_obj=self.val_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/val_losses.csv")

        # HR branches
        for obj, fname in [
            (self.val_fused_hr_metrics, "val_fused_hr"),
            (self.val_vhr_metrics, "val_vhr"),
            (self.val_sat_metrics, "val_sat"),
            (self.val_sat_soft_metrics, "val_sat_soft"),
            (self.val_fused_sat_soft_metrics, "val_fused_sat_soft"),
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, metrics_obj=obj, class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

        
            
        torch.save(self.state_dict(), f"{self.config['out_folder']}/state_dict_{epoch}.pt")

    def test_step(self, batch, batch_idx):
        (
            # Losses
            _,
            _,
            _,
            _,
            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()


        # HR metrics
        self.test_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        self.test_fused_hr_metrics.update(preds=preds_fused, target=target_cls)

        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()
            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.test_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.test_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.test_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)

            # Fused LR soft comparisons
            if p_fused_sat is not None:
                p_fused_sat_flat = p_fused_sat.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
                self.test_fused_sat_soft_metrics["SoftDice"].update(p_fused_sat, sen_label)


        return {
            "loss": None
        }

    def on_test_epoch_end(self):
        # Compute + log + export metrics at end of testing epoch
        epoch = int(self.trainer.current_epoch)



        # HR branches
        for obj, fname in [
            (self.test_fused_hr_metrics, "test_fused_hr"),
            (self.test_vhr_metrics, "test_vhr"),
            (self.test_sat_metrics, "test_sat"),
            (self.test_sat_soft_metrics, "test_sat_soft"),
            (self.test_fused_sat_soft_metrics, "test_fused_sat_soft"),
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

    def configure_optimizers(self):
        """
        Lightning hook: return optimizer and (optionally) LR scheduler config.

        - RLOP: monitor val metric at epoch end
        - cosine: stepped every optimizer step
        """
        if self.config["lr_scheduler"] == "RLOP":
            return {
                "optimizer": self.optimizer,
                "lr_scheduler": {
                    "scheduler": self.scheduler,
                    "monitor": f"{self.config['monitor']}",  # NOTE: adjust to your actual logged key
                    "interval": "epoch",
                },
            }

        elif self.config["lr_scheduler"] == "cosine":
            return {
                "optimizer": self.optimizer,
                "lr_scheduler": {
                    "scheduler": self.scheduler,
                    "interval": "step",
                },
            }

        else:
            return self.optimizer


# ----------------------------------------------------
# PL task module: end-to-end VHR+Galileo fusion training
# ----------------------------------------------------
class VhrSatFeatureFusionNet(pl.LightningModule):
    """
    Train the end-to-end fusion model with deep supervision.

    Outputs from model.forward()
    ----------------------------
    fused_logits, vhr_logits, sat_logits

    Losses
    ------
    - fused branch: DiceCE (multiclass)
    - vhr branch:   DiceCE (multiclass)
    - sat branch:   BCEWithLogits (binary sat) OR weighted soft CE (multiclass sat)

    Total loss (hard-coded weights)
    -------------------------------
    total = 0.50 * fused_hr + 0.40 * vhr_hr + 0.10 * sat + 0.05 * fused_lr

    Metrics
    -------
    Uses torchmetrics MetricCollection for:
    - multiclass: confusion matrix, accuracy, F1, per-class IoU
    - plus soft metrics (SoftDice, L1, MSE) for sat/fused_lr comparisons

    Also supports writing per-epoch metrics to CSV.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters(ignore=['model', 
                                          'criterion_vhr', 
                                          'criterion_fused',
                                          'criterion_sat',
                                          'criterion_fused_LR'])

        # Infer which Galileo backbone is being used from sat_weights_path folder name.
        # This controls feature dimensions and (for 'base') reduces batch size + uses grad accumulation.
        self.config["galileo_backbone"] = Path(self.config["sat_weights_path"]).parts[-1]

        if self.config["galileo_backbone"] == "nano":
            self.config["in_dim"] = self.config["head_input_dim"] = 128

        elif self.config["galileo_backbone"] == "tiny":
            self.config["in_dim"] = self.config["head_input_dim"] = 192

        elif self.config["galileo_backbone"] == "base":
            # Base backbone uses higher dim; also shrink batch size and accumulate grads
            self.config["in_dim"] = 768
            ori_bs = int(self.config["batch_size"])
            self.config["head_input_dim"] = int(self.config["in_dim"])
            self.config["batch_size"] = max(1, int(ori_bs / 4))
            self.config["accumulate_grad_batches"] = max(
                1, int(round(ori_bs / self.config["batch_size"]))
            )

        else:
            raise ValueError(f'Galileo backbone {self.config["galileo_backbone"]} not available')

        # --------------------------
        # Model definition
        # --------------------------
        if bool(self.config.get("separate_fused_decoder", False)):
            self.model = FeatureFusionModelSeparateDecoder(self.config)
        else:
            self.model = FeatureFusionModel(self.config)
        
        # --------------------------
        # Optimizer parameter groups
        # --------------------------
        # Split params by name: anything containing "vhr", "sat", "fusion", otherwise "other".
        
        weight_decay = float(self.config.get("weight_decay", 1e-4))
        vhr_lr = float(self.config.get("vhr_lr", 6e-4))
        sat_lr = float(self.config.get("sat_lr", 6e-4))
        fusion_lr = float(self.config.get("fusion_lr", 1e-3))
        gca_lr = float(self.config.get("gca_lr", 3e-4))
        
        other_lr = float(self.config.get("lr", 1e-3))

        vhr_decay, vhr_no_decay = [], []
        gca_decay, gca_no_decay=[], []
        sat_decay, sat_no_decay = [], []
        fusion_decay, fusion_no_decay = [], []
        other_decay, other_no_decay = [], []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            # pick the LR bucket first (your logic)
            if "vhr" in name:
                decay_bucket, no_decay_bucket = vhr_decay, vhr_no_decay
            elif name.endswith((".alpha", ".beta", ".gamma")):
                decay_bucket, no_decay_bucket = gca_decay, gca_no_decay
            elif "sat" in name:
                decay_bucket, no_decay_bucket = sat_decay, sat_no_decay
            elif "fusion" in name:
                decay_bucket, no_decay_bucket = fusion_decay, fusion_no_decay
            else:
                decay_bucket, no_decay_bucket = other_decay, other_no_decay
                
            if no_weight_decay(name):
                no_decay_bucket.append(param)
            else:
                decay_bucket.append(param)

        param_groups = [
            {"params": vhr_decay,   "lr": vhr_lr,   "weight_decay": weight_decay},
            {"params": vhr_no_decay,"lr": vhr_lr,   "weight_decay": 0.0},

            {"params": sat_decay,   "lr": sat_lr,   "weight_decay": weight_decay},
            {"params": sat_no_decay,"lr": sat_lr,   "weight_decay": 0.0},

            {"params": fusion_decay,   "lr": fusion_lr, "weight_decay": weight_decay},
            {"params": fusion_no_decay,"lr": fusion_lr, "weight_decay": 0.0},
            
            {"params": gca_decay,   "lr": gca_lr, "weight_decay": weight_decay},
            {"params": gca_no_decay,"lr": gca_lr, "weight_decay": 0.0},

            {"params": other_decay,   "lr": other_lr,     "weight_decay": weight_decay},
            {"params": other_no_decay,"lr": other_lr,     "weight_decay": 0.0},
        ]

        param_groups = [g for g in param_groups if len(g["params"]) > 0]

        self.optimizer = torch.optim.AdamW(param_groups)

        # --------------------------
        # LR Scheduler
        # --------------------------
        
        # - 'RLOP': ReduceLROnPlateau, stepped each epoch by monitored metric.
        
        if self.config["lr_scheduler"] == "RLOP":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=str(self.config["mode"]),
                factor=float(self.config["factor"]),
                patience=int(self.config["patience"]),
            )
        else:
            self.scheduler = None

        # --------------------------
        # Loss functions
        # --------------------------
        # Class weights come from config['weights_classes'] mapping:

        with torch.no_grad():
            self.class_weights = torch.FloatTensor(
                np.array(list(self.config["weights_classes"].values()))[:, 0]
            )

        # fused + vhr branches are always multiclass DiceCE (with class weights)
        self.criterion_fused = DiceCELoss(
            softmax=True,
            reduction="mean",
            include_background=bool(self.config["include_background"]),
            weight=self.class_weights,
            lambda_dice=0.5,
            lambda_ce=1.0,
        )
        self.criterion_vhr = DiceCELoss(
            softmax=True,
            reduction="mean",
            include_background=bool(self.config["include_background"]),
            weight=self.class_weights,
            lambda_dice=0.5,
            lambda_ce=1.0,
        )

        # satellite branch can be binary or multiclass depending on config["sat_classes"]
        if int(self.config["sat_classes"]) == 1:
            # For binary segmentation, use BCEWithLogitsLoss
            # pos_weight biases the positive class (DI) vs background.
            self.criterion_sat = nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor([2.0]))
        else:
          
            self.criterion_sat = nn.CrossEntropyLoss(weight=self.class_weights, reduction="none") #weighted_soft_ce
          
        # --------------------------
        # Class / label info
        # --------------------------
        self.num_classes = int(self.config["num_classes"])
        self.class_names = list(self.config["weights_classes"].keys())
        self.sat_classes = ["BG", "DI"] if int(self.config["sat_classes"]) == 1 else self.class_names

        name_to_w = {"BG": 0.25, "BB": 0.25, "CC": 0.30, "WT": 0.20}
        self.custom_f1_weights = torch.tensor(
            [name_to_w[n] for n in self.class_names], dtype=torch.float32
        )

        # --------------------------
        # Metric collections
        # --------------------------
        multiclass_metrics = MetricCollection(
            {
                "conf_matrix": ConfusionMatrix(num_classes=self.num_classes, task="multiclass"),
                "Accuracy": Accuracy(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "F1Score": F1Score(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "Class_IoU": JaccardIndex(
                    num_classes=self.num_classes,
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
            }
        )

        soft_metrics = MetricCollection(
            {
                "SoftDice": SoftDicePerClass(num_classes=self.num_classes),

            }
        )

        all_losses = MetricCollection(
            {
                "total_loss": MeanMetric(),
                "fused_vhr_loss": MeanMetric(),
                "vhr_loss": MeanMetric(),
                "sat_loss": MeanMetric(),

            }
        )

        binary_metrics = MetricCollection(
            {
                "conf_matrix": ConfusionMatrix(task="binary", num_classes=2),
                "Accuracy": BinaryAccuracy(threshold=float(self.config["prob_tresh"]), ignore_index=None),
                "F1Score": BinaryF1Score(threshold=float(self.config["prob_tresh"]), ignore_index=None),
                "Class_IoU": BinaryJaccardIndex(threshold=float(self.config["prob_tresh"]), ignore_index=None),
            }
        )
          
        self.train_purity = MetricCollection(
        {
            "BG": MeanMetric(),
            "BB":  MeanMetric(),
            "CC":  MeanMetric(),
            "WT":  MeanMetric(),

        },
        prefix="purity_",
        )
         
        if self.config["use_gated_attn"]:
            self.train_gca = MetricCollection(
                {
                    "mean": MeanMetric(),
                    "std":  MeanMetric(),
                    "min":  MeanMetric(),
                    "max":  MeanMetric(),
                    "sat_hi_frac": MeanMetric(),
                    "sat_lo_frac": MeanMetric(),
                },
                prefix="gca_",
            )


        if self.config["fusion_method"] == "weighted":
            self.train_channel_w = MetricCollection(
                {
                    "mean": MeanMetric(),
                    "std":  MeanMetric(),
                    "min":  MeanMetric(),
                    "max":  MeanMetric(),
                },
                prefix="channel_w_",
            )


        # Train metrics (separate collections for each branch)
        self.train_fused_hr_metrics = multiclass_metrics.clone()
        self.train_vhr_metrics = multiclass_metrics.clone()
        self.train_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )
        self.train_all_losses = all_losses.clone()

        # Val metrics
        self.val_all_losses = all_losses.clone()
        self.val_fused_hr_metrics = multiclass_metrics.clone()
        self.val_vhr_metrics = multiclass_metrics.clone()
        self.val_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )

        # Test metrics
        self.test_fused_hr_metrics = multiclass_metrics.clone()
        self.test_vhr_metrics = multiclass_metrics.clone()
        self.test_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )

        # Soft metrics
        self.train_sat_soft_metrics = soft_metrics.clone()
        self.val_sat_soft_metrics = soft_metrics.clone()
        self.test_sat_soft_metrics = soft_metrics.clone()

        self.train_fused_sat_soft_metrics = soft_metrics.clone()
        self.val_fused_sat_soft_metrics = soft_metrics.clone()
        self.test_fused_sat_soft_metrics = soft_metrics.clone()

        self.metrics = MetricsPlugin(host=self)

    # -----------------
    # Lightning hooks
    # -----------------

    def step(self, batch):
        """
        Shared logic for train/val/test steps.

        Expects batch keys
        ------------------
        - img:            VHR input tensor
        - msk:            one-hot target mask [B, C, H, W]
        - galileo_input:  list/tuple of tensors for Galileo encoder
        - sen_dates:      auxiliary dates tensor (passed to sat model)
        - sen_labels:     sat targets:
                          * if sat_classes==1: (B,1,Ht,Wt) or (B,Ht,Wt)
                          * else: one-hot/soft (B,C,Ht,Wt)
        - img_pth:        paths (unused here)

        Returns
        -------
        total_loss,
        loss_vhr_HR, loss_fused_HR, loss_sat, #loss_fuse_LR,
        preds_fused, preds_vhr, preds_sat, p_fused_sat,
        targets(one-hot), sen_label
        """
        img = batch["img"]
        targets = batch["msk"]
        galileo_in = batch["galileo_input"]
        dates = batch["sen_dates"]
        sen_label = batch["sen_labels"]
        self.current_paths = batch.get("img_pth", None)  # currently unused

        # Forward through fusion model -> logits for each branch
        logits_fused, logits_vhr, logits_sat = self.model(img, galileo_in, dates)

        # Branch losses (HR)
        loss_fused_HR = self.criterion_fused(logits_fused, targets)
        loss_vhr_HR = self.criterion_vhr(logits_vhr, targets)

        # Satellite branch (binary or multiclass)
        if int(self.config["sat_classes"]) == 1:
           
            sen_t = sen_label.float()
            if sen_t.dim() == 3:  # (B,Ht,Wt) -> (B,1,Ht,Wt)
                sen_t = sen_t.unsqueeze(1)
            loss_sat = self.criterion_sat(logits_sat, sen_t)

            with torch.no_grad():
                preds_sat = (torch.sigmoid(logits_sat) >= float(self.config["prob_tresh"])).float()
                p_fused_sat = None  # not used in binary path

        else:
            # Multiclass: need probs and soft CE targets
            with torch.no_grad():
                p_sat = torch.softmax(logits_sat, dim=1)     # (B,C,Ht,Wt)
                preds_sat = torch.argmax(p_sat, dim=1)       # (B,Ht,Wt)

            # main sat loss (soft CE)
            loss_sat = self.criterion_sat(logits_sat, sen_label).mean()

            # downscaled fused soft predictions to sat grid (consistency regularizer)
            with torch.no_grad():
                p_fused_hr = torch.softmax(logits_fused, dim=1)  # (B,C,H,W)


            kh = int(self.config.get("vhr_to_sat_kh", 50))
            kw = int(self.config.get("vhr_to_sat_kw", 50))
            p_fused_sat = downsample_labels_soft(p_fused_hr, kh, kw, num_classes =self.num_classes)  # (B,C,Ht,Wt)


        # Predictions for multiclass metrics (HR)
        with torch.no_grad():
            preds_fused = torch.argmax(logits_fused, dim=1)
            preds_vhr = torch.argmax(logits_vhr, dim=1)
            

        E = self.trainer.max_epochs
        e = self.current_epoch
        p = e / max(E - 1, 1)  # 0 -> 1

        w_vhr = (1 - p) * 0.30 + p * 0.10
        w_sat = (1 - p) * 0.70 + p * 0.20
        w_lr  = (1 - p) * 0.05 + p * 0.00

        total_loss = (
            loss_fused_HR
            + w_vhr * loss_vhr_HR
            + w_sat * loss_sat

        )

        return (
            # Losses
            total_loss,
            loss_vhr_HR,
            loss_fused_HR,
            loss_sat,

            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        )
        
    def on_train_start(self):
        self.model.apply(freeze_bn)

    def training_step(self, batch, batch_idx):
        (
            # Losses
            total_loss,
            loss_vhr_HR,
            loss_fused_HR,
            loss_sat,

            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()

        # Loss meters
        self.train_all_losses["total_loss"].update(total_loss)
        self.train_all_losses["fused_vhr_loss"].update(loss_fused_HR)
        self.train_all_losses["vhr_loss"].update(loss_vhr_HR)
        self.train_all_losses["sat_loss"].update(loss_sat)


        # HR metrics
        self.train_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        self.train_fused_hr_metrics.update(preds=preds_fused, target=target_cls)

        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()

            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.train_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.train_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.train_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)

            # Fused LR soft comparisons
            if p_fused_sat is not None:
                p_fused_sat_flat = p_fused_sat.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
                self.train_fused_sat_soft_metrics["SoftDice"].update(p_fused_sat, sen_label)
                
        gca = self.model.fusion_block.gca
        if getattr(gca, "last_gate_stats", None) is not None:
            for met in ["mean", "std", "min", "max", "sat_hi_frac", "sat_lo_frac"]:
                self.train_gca[f"gca_{met}"].update(gca.last_gate_stats[met])
               
                
        last_w = self.model.fusion_block.fusion_layer[0].last_w_stats if self.config["fusion_method"] == "weighted" else None
        if last_w is not None:
            for met in ["mean", "std", "min", "max"]:
                self.train_channel_w[f"channel_w_{met}"].update(last_w[met])
                
        
        purity = sen_label.mean(dim=(2,3))
        for dis,ind in zip(self.class_names, range(len(self.class_names))):
            self.train_purity[dis].update(purity[:,ind])


        return {
            "loss": total_loss
        }

    def on_train_epoch_end(self):
        # Compute + log + export metrics at end of training epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="train",
            loss_metric=None,
            metrics_obj=self.train_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/train_losses.csv")

        # HR branches
        for obj, fname in [
            (self.train_fused_hr_metrics, "train_fused_hr"),
            (self.train_vhr_metrics, "train_vhr"),
            (self.train_sat_metrics, "train_sat"),
            (self.train_sat_soft_metrics, "train_sat_soft"),
            (self.train_fused_sat_soft_metrics, "train_fused_sat_soft"),
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")
            
        if self.config["use_gated_attn"]:    
            d = self.metrics.compute_log_metrics(stage="train", metrics_obj=self.train_gca, class_names=self.class_names)
            
        if self.config["fusion_method"] == "weighted":
            d = self.metrics.compute_log_metrics(stage="train", metrics_obj=self.train_channel_w, class_names=self.class_names)
            
        d = self.metrics.compute_log_metrics(stage="train", metrics_obj=self.train_purity, class_names=self.class_names)

    def validation_step(self, batch, batch_idx):
        (
            # Losses
            total_loss,
            loss_vhr_HR,
            loss_fused_HR,
            loss_sat,

            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()

        # Loss meters
        self.val_all_losses["total_loss"].update(total_loss)
        self.val_all_losses["fused_vhr_loss"].update(loss_fused_HR)
        self.val_all_losses["vhr_loss"].update(loss_vhr_HR)
        self.val_all_losses["sat_loss"].update(loss_sat)


        # HR metrics
        self.val_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        self.val_fused_hr_metrics.update(preds=preds_fused, target=target_cls)

        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()

            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.val_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.val_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.val_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)

            # Fused LR soft comparisons
            if p_fused_sat is not None:
                p_fused_sat_flat = p_fused_sat.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
                self.val_fused_sat_soft_metrics["SoftDice"].update(p_fused_sat, sen_label)


        return {
            "loss": total_loss
        }

    def on_validation_epoch_end(self):
        # Compute + log + export metrics at end of valing epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="val",
            loss_metric=None,
            metrics_obj=self.val_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/val_losses.csv")

        # HR branches
        for obj, fname in [
            (self.val_fused_hr_metrics, "val_fused_hr"),
            (self.val_vhr_metrics, "val_vhr"),
            (self.val_sat_metrics, "val_sat"),
            (self.val_sat_soft_metrics, "val_sat_soft"),
            (self.val_fused_sat_soft_metrics, "val_fused_sat_soft"),
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, metrics_obj=obj, class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

        if bool(self.config.get("run_val_test", False)):
            self.run_test_on_val_end()
            
        #torch.save(self.state_dict(), f"{self.config['out_folder']}/state_dict_{epoch}.pt")

    def test_step(self, batch, batch_idx):
        (
            # Losses
            _,
            _,
            _,
            _,

            # Predictions
            preds_fused,
            preds_vhr,
            preds_sat,
            p_sat,
            p_fused_sat,
            # Labels
            targets,
            sen_label,
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()


        # HR metrics
        self.test_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        self.test_fused_hr_metrics.update(preds=preds_fused, target=target_cls)

        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()

            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.test_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.test_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.test_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)

            # Fused LR soft comparisons
            if p_fused_sat is not None:
                p_fused_sat_flat = p_fused_sat.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
                self.test_fused_sat_soft_metrics["SoftDice"].update(p_fused_sat, sen_label)


        return {
            "loss": None
        }

    def on_test_epoch_end(self):
        # Compute + log + export metrics at end of testing epoch
        epoch = int(self.trainer.current_epoch)



        # HR branches
        for obj, fname in [
            (self.test_fused_hr_metrics, "test_fused_hr"),
            (self.test_vhr_metrics, "test_vhr"),
            (self.test_sat_metrics, "test_sat"),
            (self.test_sat_soft_metrics, "test_sat_soft"),
            (self.test_fused_sat_soft_metrics, "test_fused_sat_soft"),
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

    def configure_optimizers(self):
        """
        Lightning hook: return optimizer and (optionally) LR scheduler config.

        - RLOP: monitor val metric at epoch end
        - cosine: stepped every optimizer step
        """
        if self.config["lr_scheduler"] == "RLOP":
            return {
                "optimizer": self.optimizer,
                "lr_scheduler": {
                    "scheduler": self.scheduler,
                    "monitor": f"{self.config['monitor']}",  # NOTE: adjust to your actual logged key
                    "interval": "epoch",
                },
            }

        elif self.config["lr_scheduler"] == "cosine":
            return {
                "optimizer": self.optimizer,
                "lr_scheduler": {
                    "scheduler": self.scheduler,
                    "interval": "step",
                },
            }

        else:
            return self.optimizer
      

# ----------------------------------------------------
# PL task module: fine-tune Galileo alone (satellite-only)
# ----------------------------------------------------
class SatOnlySegmentationTask(pl.LightningModule):
    """
    Train the end-to-end Galileo model.

    Outputs from model.forward()
    ----------------------------
    sat_logits, sat_embeddings

    Losses
    ------
    - sat branch:   BCEWithLogits (binary sat) OR weighted soft CE (multiclass sat)

    Metrics
    -------
    Uses torchmetrics MetricCollection for:
    - multiclass: confusion matrix, accuracy, F1, per-class IoU
    - plus soft metrics (SoftDice, L1, MSE) for sat/fused_lr comparisons

    Also supports writing per-epoch metrics to CSV.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters(ignore=['model', 
                                          'criterion_sat'
                                          ])

        # Infer which Galileo backbone is being used from sat_weights_path folder name.
        # This controls feature dimensions and (for 'base') reduces batch size + uses grad accumulation.
        self.config["galileo_backbone"] = Path(self.config["sat_weights_path"]).parts[-1]

        if self.config["galileo_backbone"] == "nano":
            self.config["in_dim"] = self.config["head_input_dim"] = 128

        elif self.config["galileo_backbone"] == "tiny":
            self.config["in_dim"] = self.config["head_input_dim"] = 192

        elif self.config["galileo_backbone"] == "base":
            # Base backbone uses higher dim; also shrink batch size and accumulate grads
            self.config["in_dim"] = 768
            ori_bs = int(self.config["batch_size"])
            self.config["head_input_dim"] = int(self.config["in_dim"])
            self.config["batch_size"] = max(1, int(ori_bs / 4))
            self.config["accumulate_grad_batches"] = max(
                1, int(round(ori_bs / self.config["batch_size"]))
            )

        else:
            raise ValueError(f'Galileo backbone {self.config["galileo_backbone"]} not available')

        # --------------------------
        # Model definition
        # --------------------------
        self.model = GalileoLinear(self.config)

        # --------------------------
        # Optimizer parameter groups
        # --------------------------
        # Separate encoder params vs LoRA params (if any) vs classifier head, etc.
        lora_params, encoder_params, decoder_params, head_params, other_params = [], [], [], [], []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "encoder" in name:
                encoder_params.append(param)
            elif "lora" in name:
                lora_params.append(param)
            elif "decoder" in name:
                decoder_params.append(param)
            elif "LinearClassifier" in name:
                head_params.append(param)
            else:
                other_params.append(param)

        param_groups = []

        # Full fine-tuning trains encoder weights
        if self.config["ft_type"] == "full":
            param_groups.append({"params": encoder_params, "lr": self.config["sat_lr"]})

        # LoRA fine-tuning trains only LoRA adapter params
        if self.config["ft_type"] == "lora":
            param_groups.append(
                {"params": lora_params, "lr": self.config["sat_lr"], "weight_decay": 1e-2}
            )

        # Decoder/other/head groups
        param_groups.append({"params": decoder_params, "lr": self.config["sat_lr"]})
        param_groups.append({"params": other_params, "lr": self.config["lr"]})
        param_groups.append({"params": head_params, "lr": self.config["lr"], "weight_decay": 1e-4})

        self.optimizer = torch.optim.AdamW(param_groups)

        # --------------------------
        # LR Scheduler
        # --------------------------
        
        # - 'RLOP': ReduceLROnPlateau, stepped each epoch by monitored metric.
        
        if self.config["lr_scheduler"] == "RLOP":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=str(self.config["mode"]),
                factor=float(self.config["factor"]),
                patience=int(self.config["patience"]),
            )
        else:
            self.scheduler = None

        # --------------------------
        # Loss functions
        # --------------------------
        # Class weights come from config['weights_classes'] mapping:

        with torch.no_grad():
            self.class_weights = torch.FloatTensor(
                np.array(list(self.config["weights_classes"].values()))[:, 0]
            )


        # satellite branch can be binary or multiclass depending on config["sat_classes"]
        if int(self.config["sat_classes"]) == 1:
            # For binary segmentation, use BCEWithLogitsLoss
            # pos_weight biases the positive class (DI) vs background.
            self.criterion_sat = nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor([2.0]))

        else:

            self.criterion_sat = nn.CrossEntropyLoss(weight=self.class_weights, reduction="none") #weighted_soft_ce
            

        # --------------------------
        # Class / label info
        # --------------------------
        self.num_classes = int(self.config["num_classes"])
        self.class_names = list(self.config["weights_classes"].keys())
        self.sat_classes = ["BG", "DI"] if int(self.config["sat_classes"]) == 1 else self.class_names

        name_to_w = {"BG": 0.25, "BB": 0.25, "CC": 0.30, "WT": 0.20}
        self.custom_f1_weights = torch.tensor(
            [name_to_w[n] for n in self.class_names], dtype=torch.float32
        )

        # --------------------------
        # Metric collections
        # --------------------------
        multiclass_metrics = MetricCollection(
            {
                "conf_matrix": ConfusionMatrix(num_classes=self.num_classes, task="multiclass"),
                "Accuracy": Accuracy(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "F1Score": F1Score(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "Class_IoU": JaccardIndex(
                    num_classes=self.num_classes,
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
            }
        )

        soft_metrics = MetricCollection(
            {
                "SoftDice": SoftDicePerClass(num_classes=self.num_classes),
                "SoftIoU": SoftJaccardIndexPerClass(num_classes=self.num_classes)
            }
        )

        all_losses = MetricCollection(
            {
                
                
                "sat_loss": MeanMetric(),
                
            }
        )

        binary_metrics = MetricCollection(
            {
                "conf_matrix": ConfusionMatrix(task="binary", num_classes=2),
                "Accuracy": BinaryAccuracy(threshold=float(self.config["prob_tresh"]), ignore_index=None),
                "F1Score": BinaryF1Score(threshold=float(self.config["prob_tresh"]), ignore_index=None),
                "Class_IoU": BinaryJaccardIndex(threshold=float(self.config["prob_tresh"]), ignore_index=None),
            }
        )

        
        self.train_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )
        self.train_all_losses = all_losses.clone()

        # Val metrics
        self.val_all_losses = all_losses.clone()
        
        self.val_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )

        # Test metrics
        
        self.test_sat_metrics = (
            binary_metrics.clone()
            if int(self.config["sat_classes"]) == 1
            else multiclass_metrics.clone()
        )

        # Soft metrics
        self.train_sat_soft_metrics = soft_metrics.clone()
        self.val_sat_soft_metrics = soft_metrics.clone()
        self.test_sat_soft_metrics = soft_metrics.clone()

        self.metrics = MetricsPlugin(host=self)

    # -----------------
    # Lightning hooks
    # -----------------
    def step(self, batch):
        """
        Shared logic for train/val/test steps.

        Expects batch keys
        ------------------
        - galileo_input:  list/tuple of tensors for Galileo encoder
        - sen_dates:      auxiliary dates tensor (passed to sat model)
        - sen_labels:     sat targets:
                          * if sat_classes==1: (B,1,Ht,Wt) or (B,Ht,Wt)
                          * else: one-hot/soft (B,C,Ht,Wt)
        - img_pth:        paths (unused here)

        Returns
        -------
        
        loss_sat
        preds_sat
        p_sat: class probs
        sen_label
        """
        galileo_in = batch["galileo_input"]
        dates = batch["sen_dates"]
        sen_label = batch["sen_labels"]
        self.current_paths = batch["img_pth"]
        epoch = int(self.trainer.current_epoch)

        # Forward through fusion model -> logits for each branch
        logits_sat,_,_ = self.model(galileo_in, dates)


        # Satellite branch (binary or multiclass)
        if int(self.config["sat_classes"]) == 1:
            
            sen_t = sen_label.float()
            if sen_t.dim() == 3:  # (B,Ht,Wt) -> (B,1,Ht,Wt)
                sen_t = sen_t.unsqueeze(1)
            loss_sat = self.criterion_sat(logits_sat, sen_t)

            with torch.no_grad():
                preds_sat = (torch.sigmoid(logits_sat) >= float(self.config["prob_tresh"])).float()
        else:
            # Multiclass: need probs and soft CE targets
            with torch.no_grad():
                p_sat = torch.softmax(logits_sat, dim=1)     # (B,C,Ht,Wt)
                preds_sat = torch.argmax(p_sat, dim=1)       # (B,Ht,Wt)

            # main sat loss (soft CE)
            loss_sat = self.criterion_sat(logits_sat, sen_label).mean()
            
        if torch.isnan(loss_sat):
            with open(f"{self.config['out_folder']}/NaN_tiles.csv", "a") as f:
                for pth in self.current_paths:
                    f.write(f"{pth}, {epoch}\n")
            


        return (
            # Losses
            loss_sat,
            # Predictions
            preds_sat,
            p_sat,
            # Labels
            sen_label,
        )

    def training_step(self, batch, batch_idx):
        (
            # Losses
            loss_sat,
            # Predictions
            preds_sat,
            p_sat,
            # Labels
            sen_label,
        ) = self.step(batch)


        # Loss meters
       
        self.train_all_losses["sat_loss"].update(loss_sat)


        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()

            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.train_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.train_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.train_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)
            self.train_sat_soft_metrics["SoftIoU"].update(p_sat, sen_label)

        return {
            "loss": loss_sat
        }
        
    def on_train_epoch_end(self):
        # Compute + log + export metrics at end of training epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="train",
            loss_metric=None,
            metrics_obj=self.train_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/train_losses.csv")
        # Metrics
        for obj, fname in [
            
            (self.train_sat_metrics, "train_sat"),
            (self.train_sat_soft_metrics, "train_sat_soft"),
       
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

    def validation_step(self, batch, batch_idx):
        (
            # Losses
            loss_sat,
            # Predictions
            preds_sat,
            p_sat,
            # Labels
            sen_label,
        ) = self.step(batch)

        
        # Loss meters
        self.val_all_losses["sat_loss"].update(loss_sat)

        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()

            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.val_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.val_sat_metrics.update(preds=preds_sat, target=sen_cls)

            # Soft comparisons (sat probs vs sat targets
            self.val_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)
            self.val_sat_soft_metrics["SoftIoU"].update(p_sat, sen_label)

        return {
            "loss": loss_sat
        }

    def on_validation_epoch_end(self):
        # Compute + log + export metrics at end of valing epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="val",
            loss_metric=None,
            metrics_obj=self.val_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/val_losses.csv")
        # Metrics
        for obj, fname in [
           
            (self.val_sat_metrics, "val_sat"),
            (self.val_sat_soft_metrics, "val_sat_soft"),

        ]:
            d = self.metrics.compute_log_metrics(stage=fname, metrics_obj=obj, class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

        if bool(self.config.get("run_val_test", False)):
            self.run_test_on_val_end()
            
        torch.save(self.state_dict(), f"{self.config['out_folder']}/state_dict_{epoch}.pt")

    def test_step(self, batch, batch_idx):
        (
            # Losses
            _,
            # Predictions
            preds_sat,
            p_sat,
            # Labels
            sen_label,
        ) = self.step(batch)


        # Sat metrics
        if int(self.config["sat_classes"]) == 1:
            # NOTE: preds_sat already thresholded float (B,1,Ht,Wt) in step()

            sen_t = sen_label
            if sen_t.dim() == 4 and sen_t.shape[1] == 1:
                sen_t = sen_t[:, 0]
            if preds_sat.dim() == 4 and preds_sat.shape[1] == 1:
                preds_bin = preds_sat[:, 0]
            else:
                preds_bin = preds_sat
            self.test_sat_metrics.update(preds=preds_bin, target=sen_t.long())
        else:
            # multiclass sat metrics use argmax targets
            sen_cls = torch.argmax(sen_label, dim=1).long()
            self.test_sat_metrics.update(preds=preds_sat, target=sen_cls)
            self.test_sat_soft_metrics["SoftDice"].update(p_sat, sen_label)
            self.test_sat_soft_metrics["SoftIoU"].update(p_sat, sen_label)

        return {
            "loss": None
        }

    def on_test_epoch_end(self):
        # Compute + log + export metrics at end of testing epoch
        epoch = int(self.trainer.current_epoch)

        # Metrics
        for obj, fname in [
            (self.test_sat_metrics, "test_sat"),
            (self.test_sat_soft_metrics, "test_sat_soft"),

        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

    def configure_optimizers(self):
        """
        Lightning hook: return optimizer and (optionally) LR scheduler config.

        - RLOP: monitor val metric at epoch end
        - cosine: stepped every optimizer step
        """
        if self.config["lr_scheduler"] == "RLOP":
            return {
                "optimizer": self.optimizer,
                "lr_scheduler": {
                    "scheduler": self.scheduler,
                    "monitor": f"{self.config['monitor']}",  # NOTE: adjust to your actual logged key
                    "interval": "epoch",
                },
            }

        else:
            return self.optimizer
            

# ----------------------------------------------------
# PL task module: train VHR UNet alone
# ----------------------------------------------------
class VhrOnlySegmentationTask(pl.LightningModule):
    """
    Train the end-to-end VHR model.

    Outputs from model.forward()
    ----------------------------
    vhr_logits

    Losses
    ------
    - vhr loss:   DiceCE (multiclass)
    
    Metrics
    -------
    Uses torchmetrics MetricCollection for:
    - multiclass: confusion matrix, accuracy, F1, per-class IoU

    Also supports writing per-epoch metrics to CSV.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters(ignore=['model', 
                                          'criterion_vhr'
                                          ])

        
        # --------------------------
        # Model definition
        # --------------------------
        self.model = CreateVhrModel(self.config)

        # Single optimizer for all VHR parameters
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config["vhr_lr"])

        # Scheduler selection (same logic as other tasks)
        if self.config["lr_scheduler"] == "RLOP":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=self.config["mode"],
                factor=float(self.config["factor"]),
                patience=int(self.config["patience"]),
            )
        else:
            self.scheduler = None

        # Loss weights from config
        with torch.no_grad():
            self.class_weights = torch.FloatTensor(
                np.array(list(self.config["weights_classes"].values()))[:, 0]
            )

        # vhr branches is always multiclass DiceCE (with class weights)
        
        self.criterion_vhr = DiceCELoss(
            softmax=True,
            reduction="mean",
            include_background=bool(self.config["include_background"]),
            weight=self.class_weights,
            lambda_dice=0.5,
            lambda_ce=1.0,
        )

        
        # --------------------------
        # Class / label info
        # --------------------------
        self.num_classes = int(self.config["num_classes"])
        self.class_names = list(self.config["weights_classes"].keys())
        
        name_to_w = {"BG": 0.25, "BB": 0.25, "CC": 0.30, "WT": 0.20}
        self.custom_f1_weights = torch.tensor(
            [name_to_w[n] for n in self.class_names], dtype=torch.float32
        )

        # --------------------------
        # Metric collections
        # --------------------------
        multiclass_metrics = MetricCollection(
            {
                "conf_matrix": ConfusionMatrix(num_classes=self.num_classes, task="multiclass"),
                "Accuracy": Accuracy(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "F1Score": F1Score(
                    num_classes=self.num_classes,
                    multidim_average="global",
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
                "Class_IoU": JaccardIndex(
                    num_classes=self.num_classes,
                    average=None,
                    ignore_index=None,
                    task="multiclass",
                ),
            }
        )

        
        all_losses = MetricCollection(
            {
                
                "vhr_loss": MeanMetric(),
                
            }
        )

       

        # Train metrics 
        self.train_vhr_metrics = multiclass_metrics.clone()
        
        self.train_all_losses = all_losses.clone()
        # Val metrics
        self.val_all_losses = all_losses.clone()
        
        self.val_vhr_metrics = multiclass_metrics.clone()
        
        # Test metrics
        
        self.test_vhr_metrics = multiclass_metrics.clone()
        
        self.metrics = MetricsPlugin(host=self)

    # -----------------
    # Lightning hooks
    # -----------------

    def step(self, batch):
        """
        Shared logic for train/val/test steps.

        Expects batch keys
        ------------------
        - img:            VHR input tensor
        - msk:            one-hot target mask [B, C, H, W]
        
        - img_pth:        paths (unused here)

        Returns
        -------
        
        loss_vhr_HR,
        preds_vhr,
        targets(one-hot)
        """
        img = batch["img"]
        targets = batch["msk"]
        
        _paths = batch.get("img_pth", None)  # currently unused

        # Forward through fusion model -> logits
        logits_vhr = self.model(img)[...,:500,:500]

        # Losses (HR)
        loss_vhr_HR = self.criterion_vhr(logits_vhr, targets)

        # Predictions for multiclass metrics (HR)
        with torch.no_grad():
            preds_vhr = torch.argmax(logits_vhr, dim=1)

        return (
            # Losses
            loss_vhr_HR,
            # Predictions
            preds_vhr,
            # Labels
            targets
        )

    def training_step(self, batch, batch_idx):
        (
            # Losses
            loss_vhr_HR,
            # Predictions
            preds_vhr,
            # Labels
            targets
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()

        # Loss meters
        self.train_all_losses["vhr_loss"].update(loss_vhr_HR)

        # HR metrics
        self.train_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        return {
            "loss": loss_vhr_HR
        }

    def on_train_epoch_end(self):
        # Compute + log + export metrics at end of training epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="train",
            loss_metric=None,
            metrics_obj=self.train_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/train_losses.csv")

        # HR branches
        for obj, fname in [
            (self.train_vhr_metrics, "train_vhr")
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

    def validation_step(self, batch, batch_idx):
        (
            # Losses
            loss_vhr_HR,
            # Predictions
            preds_vhr,
            # Labels
            targets
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()

        # Loss meters
        self.val_all_losses["vhr_loss"].update(loss_vhr_HR)
        # HR metrics
        self.val_vhr_metrics.update(preds=preds_vhr, target=target_cls)
        
        return {
            "loss": loss_vhr_HR
        }

    def on_validation_epoch_end(self):
        # Compute + log + export metrics at end of valing epoch
        epoch = int(self.trainer.current_epoch)

        # Losses
        d = self.metrics.compute_log_metrics(
            stage="val",
            loss_metric=None,
            metrics_obj=self.val_all_losses,
            class_names=self.class_names,
        )
        d["epoch"] = epoch
        metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/val_losses.csv")

        # HR branches
        for obj, fname in [
            
            (self.val_vhr_metrics, "val_vhr"),
            
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, metrics_obj=obj, class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

        if bool(self.config.get("run_val_test", False)):
            self.run_test_on_val_end()
            
        torch.save(self.state_dict(), f"{self.config['out_folder']}/state_dict_{epoch}.pt")

    def test_step(self, batch, batch_idx):
        (
            # Losses
            _,
            # Predictions
            preds_vhr,
            # Labels
            targets
        ) = self.step(batch)

        target_cls = torch.argmax(targets, dim=1).long()

        # HR metrics
        self.test_vhr_metrics.update(preds=preds_vhr, target=target_cls)

        return {
            "loss": None
        }

    def on_test_epoch_end(self):
        # Compute + log + export metrics at end of testing epoch
        epoch = int(self.trainer.current_epoch)

        # HR branches
        for obj, fname in [
            (self.test_vhr_metrics, "test_vhr"),
        ]:
            d = self.metrics.compute_log_metrics(stage=fname, 
            metrics_obj=obj, 
            class_names=self.class_names)
            d["epoch"] = epoch
            metrics_to_csv(d, csv_path=f"{self.config['out_folder']}/{fname}_metrics.csv")

    def configure_optimizers(self):
        """
        Lightning hook: return optimizer and (optionally) LR scheduler config.

        - RLOP: monitor val metric at epoch end
        - cosine: stepped every optimizer step
        """
        if self.config["lr_scheduler"] == "RLOP":
            return {
                "optimizer": self.optimizer,
                "lr_scheduler": {
                    "scheduler": self.scheduler,
                    "monitor": f"{self.config['monitor']}",  # NOTE: adjust to your actual logged key
                    "interval": "epoch",
                },
            }

        else:
            return self.optimizer


