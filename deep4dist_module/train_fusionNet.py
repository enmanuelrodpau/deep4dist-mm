"""
train_fusionNet.py

Training entry-point for several segmentation training styles using PyTorch Lightning:

1) vhr_only      : Train a U-Net on VHR imagery only.
2) galileo_only  : Fine-tune a Galileo satellite backbone / segmentation head on Sentinel time series only.
3) end_to_end    : Train an end-to-end fusion model (VHR + Galileo) with deep supervision / multi-loss.

The script is driven by a YAML config file (passed as CLI arg) and supports a grid-style
hyperparameter search by iterating over seeds/schedulers/lrs/fusion methods/sensors/etc.

Outputs:
- TensorBoard logs in <out_folder>/<out_model_name>/version_X/
- Checkpoints saved as .pt files
- A copy of the resolved config dumped as config_file.yml in the run folder
"""

import os
import sys
import pandas as pd
import numpy as np
import datetime
from pathlib import Path

import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning import seed_everything, Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.callbacks.progress.tqdm_progress import TQDMProgressBar

# Project modules:
# - VhrSenDataModule: LightningDataModule that loads VHR and/or Sentinel(-1/-2) time series data,
#   plus optional auxiliary modalities (e.g., SRTM, ERA5) depending on config.
from datamodule import VhrSenDataModule

# Training tasks / LightningModules:
# - VhrOnlySegmentationTask: VHR-only U-Net training wrapper.
# - SatOnlySegmentationTask: Sentinel-only Galileo fine-tuning wrapper.
# - VhrGalileoFusionNetModulatedMultiLoss: Fusion model wrapper with deep supervision / multi-loss.
from task_module import (
    VhrSatLateFusionNet,
    VhrSatFeatureFusionNet,
    SatOnlySegmentationTask,
    VhrOnlySegmentationTask,

    
)

# Utility helpers for config handling
from utils import read_config, print_config
import yaml


class StopOnNonFiniteLoss(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if loss is None or not isinstance(loss, torch.Tensor):
                return

            local_should_stop = not torch.isfinite(loss).all()

            # Make the decision consistent across all DDP ranks:
            if trainer.strategy.world_size > 1:
                # all=False => stop if ANY rank wants to stop (logical OR)
                global_should_stop = trainer.strategy.reduce_boolean_decision(local_should_stop, all=False)
            else:
                global_should_stop = bool(local_should_stop)

            if global_should_stop:
                trainer.should_stop = True
                if trainer.is_global_zero:
                    print("Non-finite loss detected on at least one rank -> stopping this run.")

# ----------------------------------------------------
# Setup for Unet VHR alone
# ----------------------------------------------------
def train_vhr_only(config):
    """
    Train a U-Net segmentation model using VHR imagery only.

    Key behavior:
    - Creates a TensorBoard log directory under: out_folder/out_model_name/version_*/
    - Monitors validation metric 'val_vhr_<monitor>' for early stopping + checkpointing.
    - Saves:
        * All checkpoints every epoch (save_top_k = -1)
        * A "last" checkpoint each epoch (renamed via CHECKPOINT_NAME_LAST)
        * A copy of the config (config_file.yml) into the run directory
    """

    # Prefer higher precision matmul kernels where available (can speed up training on supported GPUs)
    torch.set_float32_matmul_precision('high')

    # Print config to stdout for reproducibility / debugging
    print_config(config)

    # Seed RNGs for reproducibility (includes dataloader worker seeds)
    seed_everything(config["seed"], workers=True)

    # --- Output + logging directory setup ---
    # Use out_model_name as the run folder name; Lightning will append version_*.
    model_name = (
        f"{config['out_model_name']}_{config['num_epochs']}_es_{config['early_stopping_patience']}"
        f"_bs_{config['train_batch_size']}"
    )
    out_dir = Path(config["out_folder"], model_name)

    # TensorBoardLogger writes to: <save_dir>/<name>/version_X; we set name="" to avoid nested folder names
    logger = TensorBoardLogger(save_dir=out_dir.as_posix(), name="")

    # logger.log_dir is the resolved "version_X" directory created by Lightning
    out_dir = Path(logger.log_dir)

    # Store the resolved output folder back into config so downstream code knows where this run lives
    config["out_folder"] = out_dir.as_posix()

    # --- Data + model ---
    # DataModule reads config to decide which modalities to load; for VHR-only runs,
    # you typically ensure Sentinel paths are None in the config (see main() logic).
    data_module = VhrSenDataModule(config=config)

    # LightningModule for VHR U-Net training
    seg_module = VhrOnlySegmentationTask(config=config)

    # --- Callbacks ---
    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    # Save checkpoints to the run folder, monitoring a VHR validation metric
    ckpt_callback = ModelCheckpoint(
        monitor=config['monitor'],  # metric name must match what VhrOnlySegmentationTask logs
        dirpath=out_dir.as_posix(),
        filename="best_checkpoint_{epoch}",
        save_top_k=1,                 # -1 => save every epoch
        mode=config["mode"],           # "min" or "max"
        save_weights_only=True,        # save only weights to reduce disk usage
        save_last=True,                # always save "last"
        every_n_epochs=1,
        auto_insert_metric_name=True,
    )
    # Customize naming/extension for consistency with downstream tooling
    ckpt_callback.CHECKPOINT_NAME_LAST = "epoch_{epoch}_last"
    ckpt_callback.FILE_EXTENSION = ".pt"

    # Early stopping uses the same validation metric as checkpointing
    early_stop_callback = EarlyStopping(
        monitor=config['monitor'],
        min_delta=0.00,
        patience=config["early_stopping_patience"],
        mode=config["mode"],
    )

    # Progress bar refresh rate controls how often tqdm updates (useful on clusters / log throttling)
    prog_rate = TQDMProgressBar(refresh_rate=config["progress_rate"])


    callbacks = [
        early_stop_callback,
        prog_rate,
        lr_monitor,
        StopOnNonFiniteLoss(),
        
    ]
    callbacks = [c for c in callbacks if c is not None]

    # --- Trainer ---
    trainer = Trainer(
        accelerator=config["accelerator"],     # e.g. "gpu", "cpu", "auto"
        devices=config["gpus_per_node"],       # int or list, depends on environment
        strategy=config["strategy"],           # e.g. "ddp", "auto", etc.
        num_nodes=config["num_nodes"],
        max_epochs=config["num_epochs"],
        num_sanity_val_steps=0,                # skip sanity checks to reduce startup overhead
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=config["enable_progress_bar"],
        deterministic=config["deterministic"],                   # leave False unless you need strict determinism
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        accumulate_grad_batches=config["accumulate_grad_batches"],
        
        precision=config["trainer_precision"],
        benchmark=config['benchmark'],  
    )

    # Train loop (fit)
    trainer.fit(seg_module, datamodule=data_module)
    with open(out_dir / "config_file.yml", "w") as outfile:
        yaml.dump(config, outfile, default_flow_style=False)
    trainer.test(seg_module, datamodule=data_module, ckpt_path = "best")
    

    # Persist the final config used for this run (important for reproducibility)
    

# ----------------------------------------------------
# Setup for fine tuning Galileo alone
# ----------------------------------------------------
def train_sat_only(config):
    """
    Fine-tune a Galileo-based segmentation model on Sentinel time series only.

    Key behavior:
    - Constructs a descriptive model_name including epochs/patience/batch_size
      (useful for long sweeps, but may create very long folder names).
    - Monitors validation metric 'val_sat_<monitor>' for early stopping + checkpoints.
    - Saves run config to config_file.yml
    """

    torch.set_float32_matmul_precision("high")
    print_config(config)
    seed_everything(config["seed"], workers=True)

    # More descriptive run folder name for satellite-only fine-tuning
    model_name = (
        f"{config['out_model_name']}_{config['num_epochs']}_es_{config['early_stopping_patience']}"
        f"_bs_{config['train_batch_size']}"
    )
    out_dir = Path(config["out_folder"], model_name)

    logger = TensorBoardLogger(save_dir=out_dir.as_posix(), name="")
    out_dir = Path(logger.log_dir)
    config["out_folder"] = out_dir.as_posix()

    data_module = VhrSenDataModule(config=config)

    # LightningModule for Galileo fine-tuning / segmentation training
    seg_module = SatOnlySegmentationTask(config=config)

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    ckpt_callback = ModelCheckpoint(
        monitor=config['monitor'],   # "sat" validation metric naming convention
        dirpath=out_dir.as_posix(),
        filename="best_checkpoint_{epoch}",
        save_top_k=1,
        mode=config["mode"],
        save_weights_only=True,
        save_last=True,
        every_n_epochs=1,
        auto_insert_metric_name=True,
    )
    ckpt_callback.CHECKPOINT_NAME_LAST = "epoch_{epoch}_last"
    ckpt_callback.FILE_EXTENSION = ".pt"

    early_stop_callback = EarlyStopping(
        monitor=config['monitor'],
        min_delta=0.00,
        patience=config["early_stopping_patience"],
        mode=config["mode"],
    )

    prog_rate = TQDMProgressBar(refresh_rate=config["progress_rate"])

    callbacks = [
        early_stop_callback,
        prog_rate,
        lr_monitor,
        StopOnNonFiniteLoss(),
        
    ]
    callbacks = [c for c in callbacks if c is not None]

    trainer = Trainer(
        accelerator=config["accelerator"],
        devices=config["gpus_per_node"],
        strategy=config["strategy"],
        num_nodes=config["num_nodes"],
        max_epochs=config["num_epochs"],
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=config["enable_progress_bar"],
        deterministic=config["deterministic"],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        accumulate_grad_batches=1,
        precision=config["trainer_precision"],
        benchmark=config['benchmark']
    )

    trainer.fit(seg_module, datamodule=data_module)
    with open(out_dir / "config_file.yml", "w") as outfile:
        yaml.dump(config, outfile, default_flow_style=False)
    trainer.test(seg_module, datamodule=data_module, ckpt_path = "best")

    
        
# ----------------------------------------------------
# Setup for end-to-end training with deep supervision
# ----------------------------------------------------
def train_late_fusion(config):
    """
    Train the end-to-end fusion model that combines:
    - VHR branch (e.g., U-Net-like encoder/decoder)
    - Galileo satellite branch (Sentinel time series)
    - Fusion module (method selected by config['fusion_method'])
    with multi-loss / deep supervision (implementation inside the LightningModule).

    Key behavior:
    - Monitors validation metric 'val_fused_<monitor>'
    - Uses accumulate_grad_batches from config (often needed for large models)
    """

    torch.set_float32_matmul_precision("high")
    print_config(config)
    seed_everything(config["seed"], workers=True)

    # Use shorter folder name during hyperparam search (avoids extremely long paths),
    # otherwise create a descriptive one for normal runs.

    model_name = (
        f"{config['out_model_name']}_{config['fusion_method']}_gca_{config['use_gated_attn']}_{config['num_epochs']}_es_{config['early_stopping_patience']}"
        f"_bs_{config['train_batch_size']}_accum_grad_{config['accumulate_grad_batches']}"
    )
    
    
    out_dir = Path(config["out_folder"], model_name)

    logger = TensorBoardLogger(save_dir=out_dir.as_posix(), name="")
    out_dir = Path(logger.log_dir)
    config["out_folder"] = out_dir.as_posix()
    
    data_module = VhrSenDataModule(config=config)

    # Fusion LightningModule (handles forward pass + loss computation + metrics)
    seg_module = VhrSatLateFusionNet(config=config)

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    ckpt_callback = ModelCheckpoint(
        monitor=config['monitor'],#f"val_fused_{config['monitor']}",
        dirpath=out_dir.as_posix(),
        filename="best_checkpoint_{epoch}",
        save_top_k=1,
        mode=config["mode"],
        save_weights_only=True,
        save_last=True,
        every_n_epochs=1,
        auto_insert_metric_name=True,
    )
    ckpt_callback.CHECKPOINT_NAME_LAST = "epoch_{epoch}_last"
    ckpt_callback.FILE_EXTENSION = ".pt"

    early_stop_callback = EarlyStopping(
        monitor=config['monitor'],#f"val_fused_{config['monitor']}",
        min_delta=0.00,
        patience=config["early_stopping_patience"],
        mode=config["mode"],
    )

    prog_rate = TQDMProgressBar(refresh_rate=config["progress_rate"])
    
    callbacks = [
        early_stop_callback,
        prog_rate,
        lr_monitor,
        StopOnNonFiniteLoss(),
        
    ]
    callbacks = [c for c in callbacks if c is not None]

    trainer = Trainer(
        accelerator=config["accelerator"],
        devices=config["gpus_per_node"],
        strategy=config["strategy"],
        num_nodes=config["num_nodes"],
        max_epochs=config["num_epochs"],
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=config["enable_progress_bar"],
        deterministic=config["deterministic"],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        # For fusion runs we often need gradient accumulation to fit memory constraints
        accumulate_grad_batches=config["accumulate_grad_batches"],
        precision=config["trainer_precision"],
        detect_anomaly=False,
        benchmark=config['benchmark']
    )

    trainer.fit(seg_module, datamodule=data_module)
    with open(out_dir / "config_file.yml", "w") as outfile:
        yaml.dump(config, outfile, default_flow_style=False)
    trainer.test(seg_module, datamodule=data_module, ckpt_path = "best")

    
        
        
# ----------------------------------------------------------------------------
# Setup for end-to-end training with deep supervision and feature level fusion
# ----------------------------------------------------------------------------
def train_feature_fusion(config):
    """
    Train the end-to-end fusion model that combines:
    - VHR branch (e.g., U-Net-like encoder/decoder)
    - Galileo satellite branch (Sentinel time series)
    - Fusion module (method selected by config['fusion_method'])
    with multi-loss / deep supervision (implementation inside the LightningModule).

    Key behavior:
    - Monitors validation metric 'val_fused_<monitor>'
    - Uses accumulate_grad_batches from config (often needed for large models)
    """

    torch.set_float32_matmul_precision("high")
    print_config(config)
    seed_everything(config["seed"], workers=True)

    model_name = (
        f"{config['out_model_name']}_{config['fusion_method']}_gca_{config['use_gated_attn']}_{config['num_epochs']}_es_{config['early_stopping_patience']}"
        f"_bs_{config['train_batch_size']}_accum_grad_{config['accumulate_grad_batches']}"
    )
        
    
    out_dir = Path(config["out_folder"], model_name)

    logger = TensorBoardLogger(save_dir=out_dir.as_posix(), name="")
    out_dir = Path(logger.log_dir)
    config["out_folder"] = out_dir.as_posix()
    
    data_module = VhrSenDataModule(config=config)

    # Fusion LightningModule (handles forward pass + loss computation + metrics)
    seg_module = VhrSatFeatureFusionNet(config=config)

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    ckpt_callback = ModelCheckpoint(
        monitor=config['monitor'],#f"val_fused_{config['monitor']}",
        dirpath=out_dir.as_posix(),
        filename="best_checkpoint_{epoch}",
        save_top_k=1,
        mode=config["mode"],
        save_weights_only=True,
        save_last=True,
        every_n_epochs=1,
        auto_insert_metric_name=True,
    )
    ckpt_callback.CHECKPOINT_NAME_LAST = "epoch_{epoch}_last"
    ckpt_callback.FILE_EXTENSION = ".pt"

    early_stop_callback = EarlyStopping(
        monitor=config['monitor'],#f"val_fused_{config['monitor']}",
        min_delta=0.00,
        patience=config["early_stopping_patience"],
        mode=config["mode"],
    )

    prog_rate = TQDMProgressBar(refresh_rate=config["progress_rate"])
    
    callbacks = [
        early_stop_callback,
        prog_rate,
        lr_monitor,
        StopOnNonFiniteLoss(),
        
    ]
    callbacks = [c for c in callbacks if c is not None]

    trainer = Trainer(
        accelerator=config["accelerator"],
        devices=config["gpus_per_node"],
        strategy=config["strategy"],
        num_nodes=config["num_nodes"],
        max_epochs=config["num_epochs"],
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=config["enable_progress_bar"],
        deterministic=config["deterministic"],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        # For fusion runs we often need gradient accumulation to fit memory constraints
        accumulate_grad_batches=config["accumulate_grad_batches"],
        precision=config["trainer_precision"],
        detect_anomaly=False,
        benchmark=config['benchmark']
    )

    trainer.fit(seg_module, datamodule=data_module)
    
    with open(out_dir / "config_file.yml", "w") as outfile:
        yaml.dump(config, outfile, default_flow_style=False)
        
        
    trainer.test(seg_module, datamodule=data_module, ckpt_path = "best")

if __name__ == "__main__":
    
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False) 
    """
    CLI entry point.

    Usage:
        python train_fusionNet.py <config_path>

    Behavior:
    - Loads YAML config.
    - If run_ablation == True, will run the ablation as presented in the paper.
    - Otherwise, runs a single training job according to config["training_style"].
    """

    if len(sys.argv) < 2:
        print("Usage: python train_fusionNet.py <config_path>, <yaml name pattern>")
        sys.exit(1)

    config_path = sys.argv[1]
    pattern = sys.argv[2]
    
    config_path = Path(config_path)
    config_list = list(config_path.glob(f"*{pattern}*"))
    config_list = list(reversed(sorted(config_list)))

    metadata_list = {
                "fold_1": "/data/metadata/fold_1.csv",
                "fold_2": "/data/metadata/fold_2.csv",
                "fold_3": "/data/metadata/fold_3.csv",
                "fold_4": "/data/metadata/fold_4.csv",
                "fold_5": "/data/metadata/fold_5.csv"
    }
    
    vis = ['NBR']
    sensors = ["SENX"] 
    ts_l = [24]

    for conf_p in config_list:
        config = read_config(conf_p.as_posix())
        out_folder = Path(config["out_folder"])
        
        
        if config["run_ablation"]:
            vis = ['NBR', None] 
            sensors = ["SENX", "SEN2", "SEN1"] 
            ts_l = [24, 12, 6]

            
        for fold,pth in metadata_list.items():
            finished_config = list((out_folder/str(fold)).glob(f'**/*{config["out_model_name"]}*/*config_file.yml*'))
            finished_config = [read_config(x) for x in finished_config]
            ext_runs = {
                "VI": [],
                "ts_length": [],
                "sensor": [],
                "path": [],
            }

            for i, config in enumerate(finished_config):
                has_sen1 = config["sen1_dir_path"] is not None
                has_sen2 = config["sen2_dir_path"] is not None

                if has_sen1 and has_sen2:
                    sensor = "SENX"
                elif has_sen1:
                    sensor = "SEN1"
                elif has_sen2:
                    sensor = "SEN2"
                else:
                    sensor = None

                ext_runs["VI"].append(config.get("add_vi"))
                ext_runs["ts_length"].append(config.get("ts_length"))
                ext_runs["sensor"].append(sensor)
                ext_runs["path"].append(f"version_{i}")
                
            processed_df = pd.DataFrame(ext_runs)
            
            processed_df["VI"] = processed_df["VI"].where(processed_df["VI"].notna(), None)

            processed_combinations = set(
                zip(
                    processed_df["VI"],
                    processed_df["ts_length"],
                    processed_df["sensor"],
                )
            )
            
            for vi in vis:
                for sensor in sensors:
                    for tl in ts_l:
                        
                        current_combination = (vi, tl, sensor)
                        
                        if current_combination in processed_combinations:
                            print(
                                f"Skipping already processed combination: "
                                f"VI={vi}, ts_length={tl}, sensor={sensor}"
                            )
                            continue

                        config = read_config(conf_p.as_posix())
                        config['path_metadata'] = pth
                        config['out_folder'] = Path(f'{out_folder}/{fold}/').resolve().as_posix()
                        config['use_latlon'] = False
                        config['add_vi'] = vi
                        config["ts_length"] = tl
                                          
                        if sensor == "SEN1" and vi is not None:
                            continue
                        
                        if sensor == "SENX":
                            config["sen1_dir_path"] = config["sen1_dir_path"]
                            config["sen2_dir_path"] = config["sen2_dir_path"]
                        elif sensor == "SEN2":
                            config["sen1_dir_path"] = None
                            config["sen2_dir_path"] = config["sen2_dir_path"]
                        elif sensor == "SEN1":
                            config["sen1_dir_path"] = config["sen1_dir_path"]
                            config["sen2_dir_path"] = None
                        elif sensor == "VHR":
                            config["sen1_dir_path"] = None
                            config["sen2_dir_path"] = None
                        else:
                            raise ValueError("You must provide Sentinel-1 or Sentinel-2 data directory")
                        
                        model_name = (
                                f"{config['out_model_name']}_{sensor}_gca_{config.get('use_gated_attn', False)}_{config['num_epochs']}_es_{config['early_stopping_patience']}"
                                f"_bs_{config['train_batch_size']}_accum_grad_{config['accumulate_grad_batches']}_ts_{tl}MS"
                            )
                            
                        config['out_model_name'] = config['out_model_name']
                            
                        
                            
                        if config["training_style"] == "sat_only":
                            # Satellite-only: disable VHR input
                            config["vhr_img_dir_path"] = None
                            backbone = Path(config["sat_weights_path"]).parts[-1]
                            print(f"Starting training Galileo model backbone: {backbone}")
                            train_sat_only(config)
                            
                        elif config["training_style"] == "vhr_only":
                            print("Starting training VHR U-net only model")
                            train_vhr_only(config)

                        elif config["training_style"] == "late_fusion":
                            backbone = Path(config["sat_weights_path"]).parts[-1]
                            print("Starting training VHR-SAT--Late-Fusion end-to-end:")
                            train_late_fusion(config)
                        elif config["training_style"] == "feature_fusion":
                            backbone = Path(config["sat_weights_path"]).parts[-1]
                            print("Starting training VHR-SAT Feature-Fusion level end-to-end:")
                            train_feature_fusion(config)
                        
                        else:
                            print(f"Training style: {config['training_style']} not implemented")
