"""
Dataset + LightningDataModule for VHR / Sentinel(-1/-2) / auxiliary (ERA5, SRTM) training.

This module provides:
- VhrSenDataset: torch.utils.data.Dataset that loads one "tile" sample consisting of:
    * Optional VHR image + segmentation mask
    * Optional Sentinel-1 raster time series (SAR)
    * Optional Sentinel-2 raster time series (optical)
    * Optional ERA5 per-tile time series (tabular, loaded from CSV)
    * Optional SRTM per-tile raster (DEM + slope/derived band)
    
* Returns: 
    * Optional: the VHR image/mask. 
    * Optional: "galileo_input" tuple constructed via construct_galileo_input(), matching the expected
      input structure for a Galileo model (space-time, space-only, time-only, static + masks).
    * Optional: derived labels for satellite-only supervision (binary or multiclass).
    * Optional: Sentinel time series dates.

- VhrSenDataModule: PyTorch Lightning DataModule that instantiates train/val/test datasets
  based on a metadata CSV with a "split" column and "tile_name" column.

Notes for contributors:
- Most modalities are optional (paths can be None). The dataset returns a dict containing only
  available tensors.
- Temporal handling:
    * Stacks rasters by date, aligns S1/S2 on common dates, optionally inserts missing monthly steps,
      crops to last ts_length steps, and optionally interpolates missing values.
    * Pads the time dimension to ts_length using zeros (redundant step to remove in the future) and sets a time/space_time mask accordingly.
- Augmentations (Kornia):
    * Geometric flips applied consistently across VHR, Sentinel stacks (flattened across time), SRTM, and mask.
    * Optional spectral (channel dropout) on VHR.
    * Optional temporal dropout via mask augmentation for Galileo inputs.
"""


import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

import kornia.augmentation as K

import rasterio
from pyproj import Transformer

from pathlib import Path
import re
import datetime
import numpy as np
import pandas as pd

from typing import List, Dict, Union
import math


class VhrSenDataset(Dataset):
    """
    Dataset that loads one sample (tile) and returns a dict with available modalities.

    Parameters
    ----------
    tile_list:
        List of tile IDs (strings) to index into.
    vhr_img_dir_path / vhr_msk_dir_path:
        Root directories for VHR images and masks. Each tile is expected as <tile>.tif.
    sen1_dir_path / sen2_dir_path:
        Root directories containing per-tile folders with time-stamped rasters.
        - sen1_direction controls which S1 rasters to select (ascending/descending).
    era5_dir_path:
        Root directory for ERA5 CSVs; expected structure: era5_dir_path/{t2m,tp}/<tile>.csv.
    srtm_dir_path:
        Root directory for SRTM rasters; expected: <tile>.tif with 2 bands.
    vhr_channels / sen1_channels / sen2_channels:
        1-indexed band indices passed to rasterio.read().
    ts_length:
        Target number of timesteps (last ts_length are used, then padded if needed).
    fill_missing:
        If True, linearly interpolate zeros along time dimension for S1/S2.
    add_vi:
        Optional vegetation index name ("NDVI", "NBR", "NDWI") computed from Sentinel-2 and injected
        into the Galileo space_time_x last channel.
    num_classes:
        Number of segmentation classes for VHR mask one-hot encoding.
    sat_classes:
        Satellite supervision label space:
        - 1: binary label derived from VHR mask (foreground vs background)
        - num_classes: use the full VHR one-hot mask as satellite label
    use_augmentations:
        If True, apply Kornia augmentations (geometric + spectral/temporal masking).
    """

    def __init__(
        self,
        tile_list: List = None,
        config: Dict = None
    ):
        # --- inputs / paths ---
        self.config = config
        self.tile_list = tile_list or []

        # Convert string paths to Path objects; keep None when modality is disabled
        self.vhr_img_dir_path = Path(self.config["vhr_img_dir_path"])/'image' if self.config["vhr_img_dir_path"] is not None else None
        self.vhr_msk_dir_path = Path(self.config["vhr_msk_dir_path"])/'mask' if self.config["vhr_msk_dir_path"] is not None else None

        self.sen1_dir_path = Path(self.config["sen1_dir_path"]) if self.config["sen1_dir_path"] is not None else None
        self.sen1_direction = self.config["sen1_direction"]
        self.sen2_dir_path = Path(self.config["sen2_dir_path"]) if self.config["sen2_dir_path"] is not None else None

        self.era5_dir_path = Path(self.config["era5_dir_path"]) if self.config["era5_dir_path"] is not None else None
        self.srtm_dir_path = Path(self.config["srtm_dir_path"]) if self.config["srtm_dir_path"] is not None else None

        # --- dataset configuration ---
        self.vhr_channels = self.config["vhr_channels"]
        self.num_classes = self.config["num_classes"]
        self.sat_classes = self.config["sat_classes"]
        self.use_augmentations = self.config["use_augmentations"]

        self.ts_length = self.config["ts_length"]
        self.sen1_channels = self.config["sen1_channels"]
        self.sen2_channels = self.config["sen2_channels"]
        self.add_vi = self.config["add_vi"]

        self.sen2_vi = [x for x in self.add_vi if x in ["NDVI", "NBR", "NDWI"] ] if self.add_vi is not None else None
        self.sen1_vi = [x for x in self.add_vi if x in ["VV_VH", "VV/VH", "RVI"] ] if self.add_vi is not None else None

        # --- normalization constants ---
        # VHR uses min-max with precomputed low/high quantiles (per channel).
        # Sentinel and aux modalities use mean/std scaling (project-specific).
        self.norm_dict = {
            "vhr": {"q_low": [15, 26, 24, 75, 0], "q_hi": [162, 158, 148, 239, 186]},
            "sen1": {"mean": [25.0] * 2, "sd": [25.0] * 2},
            "sen2": {"mean": [0.0] * 10, "sd": [10000.0] * 10},
            # ERA5: mean/sd chosen so normalized values are roughly in a stable range
            "era5": {"mean": [272.15, 0.0], "sd": [35.0, 0.03]},
            "tc": {"mean": [0.0] * 3, "sd": [4548, 8882, 2000]},
            "srtm": {"mean": [0.0] * 2, "sd": [2000.0, 50.0]},
        }

        # Pre-shaped mean/std tensors for broadcasting over (T,C,H,W)
        self.S1_MEAN = torch.as_tensor(self.norm_dict["sen1"]["mean"], dtype=torch.float32).view(1, -1, 1, 1)
        self.S1_STD = torch.as_tensor(self.norm_dict["sen1"]["sd"], dtype=torch.float32).view(1, -1, 1, 1)

        self.S2_MEAN = torch.as_tensor(self.norm_dict["sen2"]["mean"], dtype=torch.float32).view(1, -1, 1, 1)
        self.S2_STD = torch.as_tensor(self.norm_dict["sen2"]["sd"], dtype=torch.float32).view(1, -1, 1, 1)

        # --- augmentations ---
        # 0: VHR spectral dropout (randomly drop channels)
        # 1: geometric flips applied consistently to multiple inputs + mask
        # 2: temporal mask dropout (implemented by manipulating Galileo masks)
        self.augmentations = [
            K.RandomChannelDropout(num_drop_channels=2, fill_value=0.0, p=0.5, same_on_batch=False, keepdim=True),
            K.AugmentationSequential(
                K.RandomVerticalFlip(p=0.5),
                K.RandomHorizontalFlip(p=0.5),
                # data_keys indicates types for each positional input; here we treat 4 as "input" and last as "mask"
                data_keys=["input", "input", "input", "input", "mask"],
                same_on_batch=True,
                keepdim=True,
            ),
            K.RandomChannelDropout(num_drop_channels=2, fill_value=1.0, p=1.0, same_on_batch=True),
        ]

        # Sentinel-2 band name -> channel index mapping (0-indexed within sen2 tensor)
        self.s2_band_map = {
            "B2": 0,    # Blue
            "B3": 1,    # Green
            "B4": 2,    # Red
            "B5": 3,
            "B6": 4,
            "B7": 5,
            "B8": 6,    # NIR
            "B8A": 7,
            "B11": 8,   # SWIR1
            "B12": 9,   # SWIR2
        }

    # ---------------- helper methods ----------------
    def read_img(self, raster_file, channels) -> torch.Tensor:
        """Read selected bands from a raster file and return a float tensor shaped (C,H,W)."""
        with rasterio.open(raster_file) as src_img:
            array = src_img.read(channels)
            array = torch.tensor(array, dtype=torch.float).clone()
        return array

    def read_msk(self, raster_file) -> torch.Tensor:
        """
        Read a single-band mask raster and return one-hot tensor (K,H,W).
        Returns None if mask path is missing.
        """
        if self.vhr_msk_dir_path and Path(raster_file).exists():
            with rasterio.open(raster_file) as src_msk:
                array = src_msk.read(1)
                array = F.one_hot(
                    torch.as_tensor(array, dtype=torch.long), num_classes=self.num_classes
                ).permute(2, 0, 1)
            return array
        return None

    def downsample_labels_soft(self, y_vhr: torch.Tensor, kh: int, kw: int):
        if y_vhr.dim() ==3:
            y_vhr= y_vhr.argmax(dim=0)
        H, W = y_vhr.shape
        blocks = y_vhr.unfold(1, kh, kh).unfold(2, kw, kw)
        blocks = blocks.contiguous().view(H//kh, W//kw, kh*kw) 
        counts = torch.zeros((H//kh, W//kw, self.num_classes), device=y_vhr.device, dtype=torch.int32)
        for c in range(self.num_classes):
            counts[..., c] = (blocks == c).sum(dim=-1).float()

        denom = counts.sum(dim=-1, keepdim=True).clamp_min(1e-8)            # (B,h,w,1)
        props = counts / denom                                             # (B,h,w,C)

        props = props.permute(2, 0, 1).contiguous()   
        return props
        
    def compute_vi(self, sen2: torch.Tensor, vi_name: str, eps: float = 1e-6) -> torch.Tensor:
        """
        Compute vegetation index from Sentinel-2 bands.

        Accepts:
        - (C,H,W)  : single timestep
        - (T,C,H,W): time series

        Returns:
        - same time dimensionality as input (either (H,W) or (T,H,W)).
        """
        if sen2.ndim == 3:
            sen2 = sen2.unsqueeze(0)
            squeeze_time = True
        elif sen2.ndim == 4:
            squeeze_time = False
        else:
            raise ValueError("sen2 must have shape (T, C, H, W) or (C, H, W).")

        vi = vi_name.strip().upper()
        B = self.s2_band_map

        if vi == "NDVI":
            nir = sen2[:, B["B8"], ...]
            red = sen2[:, B["B4"], ...]
            out = (nir - red) / (nir + red + eps)

        elif vi == "NBR":
            nir = sen2[:, B["B8"], ...]
            swir2 = sen2[:, B["B12"], ...]
            out = (nir - swir2) / (nir + swir2 + eps)

        elif vi == "NDWI":
            green = sen2[:, B["B3"], ...]
            nir = sen2[:, B["B8"], ...]
            out = (green - nir) / (green + nir + eps)

        else:
            raise ValueError(
                f"Unsupported vegetation index '{vi_name}'. Supported: NDVI, NBR, NDWI."
            )

        if squeeze_time:
            out = out.squeeze(0)
        return out

    def min_max_normalize(self, tensor, q_low, q_hi) -> torch.Tensor:
        """Min-max normalize per channel using provided low/high quantiles."""
        q_low = torch.as_tensor(q_low, dtype=tensor.dtype, device=tensor.device)[:, None, None]
        q_hi = torch.as_tensor(q_hi, dtype=tensor.dtype, device=tensor.device)[:, None, None]
        epsilon = 1e-12
        tensor = (tensor - q_low) / ((q_hi - q_low) + epsilon)
        return tensor

    def pad_to_multiple_of_32(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pad (C,H,W) tensor so H and W are multiples of 32 (often required by U-Net-style models).
        """
        C, H, W = x.shape
        H_pad = ((H + 31) // 32) * 32
        W_pad = ((W + 31) // 32) * 32
        if H_pad == H and W_pad == W:
            return x
        return F.pad(x, (0, W_pad - W, 0, H_pad - H), mode="constant", value=0)

    def read_dates(self, sen_common_dates: List[str], vhr_date: str):
        """
        Create date metadata for Galileo temporal encoding.

        Returns:
        - days_difference:  (T,) days between VHR date and each Sentinel date
        - months_difference: (T,) difference in months between VHR and Sentinel dates
        - sen_dates: array of datetime objects for Sentinel dates
        - vhr_date_list: list of VHR date repeated (len=T)

        Note: vhr_date is collapsed to a single max() value in the DataFrame; adjust if you need
        per-timestep VHR dates.
        """
        sen_dates = sen_common_dates
        vhr_date_list = [vhr_date for _ in range(len(sen_dates))]
        dates_df = pd.DataFrame(
            {
                "sen_date": pd.to_datetime(sen_dates),
                "vhr_date": pd.to_datetime(vhr_date_list).max(),
            }
        )
        days_difference = (dates_df["vhr_date"] - dates_df["sen_date"]).dt.days.to_numpy()
        dates_arr = [datetime.datetime(int(d[0:4]), int(d[4:6]), int(d[6:8])) for d in sen_dates]
        months_difference = (dates_df["vhr_date"].dt.year - dates_df["sen_date"].dt.year) * 12 + (
            dates_df["vhr_date"].dt.month - dates_df["sen_date"].dt.month
        )
        return days_difference, months_difference.to_numpy(), np.array(dates_arr), np.array(vhr_date_list)

    def extract_date(self, fname):
        """Extract YYYYMMDD from a filename path using the pattern '/YYYYMMDD_'."""
        match = re.search(r"/(\d{8})_", fname)
        return match.group(1) if match else None

    def raster_dict_by_date(self, raster_list):
        """Build {date_str: filepath} mapping from a list of raster paths."""
        return {self.extract_date(f): f for f in raster_list}

    def align_and_stack_rasters(
        self,
        s1_rast_list: List[str],
        s2_rast_list: List[str],
        sen1_channels: List[int],
        sen2_channels: List[int],
    ):
        """
        Align S1 and S2 rasters by common dates and return per-date stacks.

        Returns:
        - sen1_stack: list of (C1,H,W) tensors, ordered by common_dates
        - sen2_stack: list of (C2,H,W) tensors, ordered by common_dates
        - common_dates: sorted list of date strings present in both S1 and S2
        """
        s1_dict = self.raster_dict_by_date(s1_rast_list)
        s2_dict = self.raster_dict_by_date(s2_rast_list)
        common_dates = sorted(set(s1_dict.keys()) & set(s2_dict.keys()))
        sen1_stack, sen2_stack = [], []

        for date in common_dates:
            # If a modality is missing for a date, create a zero tensor matching the other modality's spatial size.
            img_s1 = (
                self.read_img(s1_dict[date], self.sen1_channels)
                if date in s1_dict
                else torch.zeros(self.read_img(s2_dict[date], self.sen2_channels).shape[-2:])
                .unsqueeze(0)
                .repeat(len(self.sen1_channels), 1, 1)
            )
            img_s2 = (
                self.read_img(s2_dict[date], self.sen2_channels)
                if date in s2_dict
                else torch.zeros(self.read_img(s1_dict[date], self.sen1_channels).shape[-2:])
                .unsqueeze(0)
                .repeat(len(self.sen2_channels), 1, 1)
            )
            sen1_stack.append(img_s1)
            sen2_stack.append(img_s2)

        return sen1_stack, sen2_stack, common_dates
        
    def get_center_long_lat(self,file_name):
        with rasterio.open(file_name) as src:
            band1 = src.read(1)
            height = band1.shape[0]
            width = band1.shape[1]
            # Generate pixel grid
            cols, rows = np.meshgrid(np.arange(width), np.arange(height))
            # Get x, y coordinates in the raster CRS
            xs, ys = rasterio.transform.xy(src.transform, rows, cols)
            # Flatten for transformation
            xs_flat =np.array(xs).mean()#[5,5]
            ys_flat = np.array(ys).mean()#[5,5]
            # Set up transformer to EPSG:4326
            transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            lons_flat, lats_flat = transformer.transform(xs_flat, ys_flat)
            # Reshape to original raster shape

            return lats_flat,lons_flat

    def to_cartesian(self,
        lat: Union[float, np.ndarray, torch.Tensor], lon: Union[float, np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if isinstance(lat, float):
            assert -90 <= lat <= 90, f"lat out of range ({lat}). Make sure you are in EPSG:4326"
            assert -180 <= lon <= 180, f"lon out of range ({lon}). Make sure you are in EPSG:4326"
            assert isinstance(lon, float), f"Expected float got {type(lon)}"
            # transform to radians
            lat = lat * math.pi / 180
            lon = lon * math.pi / 180
            x = math.cos(lat) * math.cos(lon)
            y = math.cos(lat) * math.sin(lon)
            z = math.sin(lat)
            return np.array([x, y, z])
        elif isinstance(lon, np.ndarray):
            assert -90 <= lat.min(), f"lat out of range ({lat.min()}). Make sure you are in EPSG:4326"
            assert 90 >= lat.max(), f"lat out of range ({lat.max()}). Make sure you are in EPSG:4326"
            assert -180 <= lon.min(), f"lon out of range ({lon.min()}). Make sure you are in EPSG:4326"
            assert 180 >= lon.max(), f"lon out of range ({lon.max()}). Make sure you are in EPSG:4326"
            assert isinstance(lat, np.ndarray), f"Expected np.ndarray got {type(lat)}"
            # transform to radians
            lat = lat * math.pi / 180
            lon = lon * math.pi / 180
            x_np = np.cos(lat) * np.cos(lon)
            y_np = np.cos(lat) * np.sin(lon)
            z_np = np.sin(lat)
            return np.stack([x_np, y_np, z_np], axis=-1)
        elif isinstance(lon, torch.Tensor):
            assert -90 <= lat.min(), f"lat out of range ({lat.min()}). Make sure you are in EPSG:4326"
            assert 90 >= lat.max(), f"lat out of range ({lat.max()}). Make sure you are in EPSG:4326"
            assert -180 <= lon.min(), f"lon out of range ({lon.min()}). Make sure you are in EPSG:4326"
            assert 180 >= lon.max(), f"lon out of range ({lon.max()}). Make sure you are in EPSG:4326"
            assert isinstance(lat, torch.Tensor), f"Expected torch.Tensor got {type(lat)}"
            # transform to radians
            lat = lat * math.pi / 180
            lon = lon * math.pi / 180
            x_t = torch.cos(lat) * torch.cos(lon)
            y_t = torch.cos(lat) * torch.sin(lon)
            z_t = torch.sin(lat)
            return torch.stack([x_t, y_t, z_t], dim=-1)
        else:
            raise AssertionError(f"Unexpected input type {type(lon)}")

    # ---------------- Dataset API ----------------
    def __len__(self):
        """Number of tiles in this dataset split."""
        return len(self.tile_list)

    def __getitem__(self, index):
        """
        Load a sample and return a dict containing any available tensors.

        Output keys (present only when available):
        - 'img'        : VHR image tensor (C,H,W)
        - 'msk'        : VHR one-hot mask (K,H,W)
        - 'img_pth'    : original VHR image path (string)
        - 'galileo_input': tuple of Galileo tensors (space_time_x, space_x, time_x, static_x, ... masks ..., months)
        - 'sen_dates'  : tensor of days difference to VHR date (T,)
        - 'sen_labels' : satellite supervision label (binary or K,H,W depending on sat_classes)
        """
        tile = self.tile_list[index]

        # Initialize placeholders so we can conditionally fill them
        vhr_img_pth = None
        vhr_img = None
        vhr_msk = None
        s1_rast_list = []
        s2_rast_list = []
        sen1 = None
        sen2 = None
        era5 = None
        srtm = None
        galileo_input = None
        T_length = 0
        sen_label = None
        all_dates = []
        days_difference = None
        days_difference_t = None
        months = None
        t_mask = None
        self.ts_length = self.ts_length if self.ts_length is not None else 0
        out_dict = None
        interpolation_ = None
        latlon = None
        vi_t = None
        
        try:

            # --- VHR image ---
            if self.vhr_img_dir_path is not None:
                vhr_img_pth = self.vhr_img_dir_path / f"{tile}.tif"
                vhr_img = self.read_img(vhr_img_pth, self.vhr_channels)  # (C,H,W)
                if len(self.vhr_channels ) < 5:
                    C,H,W = vhr_img.shape
                    vhr_missing_channels = torch.zeros((int(5-C),H,W))
                    vhr_img = torch.cat([vhr_img,vhr_missing_channels], dim = 0)

            # --- Sentinel raster lists (paths) ---
            if self.sen1_dir_path is not None:
                s1_tile = self.sen1_dir_path / tile
                s1_rast_list = [pth.as_posix() for pth in list(s1_tile.glob(f"*{self.sen1_direction}*"))]
                latlon = torch.as_tensor(self.get_center_long_lat(s1_rast_list[0]), dtype=torch.float)

            if self.sen2_dir_path is not None:
                s2_tile = self.sen2_dir_path / tile
                s2_rast_list = [pth.as_posix() for pth in list(s2_tile.glob("*.tif"))]
                interpolation_ = pd.read_csv(list(s2_tile.glob("*.txt"))[0])
                latlon = torch.as_tensor(self.get_center_long_lat(s2_rast_list[0]), dtype=torch.float)

            # --- Load stacks depending on enabled modalities ---
            if self.sen1_dir_path is not None and self.sen2_dir_path is not None:
                # Align by date intersection
                sen1, sen2, all_dates = self.align_and_stack_rasters(
                    s1_rast_list, s2_rast_list, self.sen1_channels, self.sen2_channels
                )
                # VHR date extracted from filename convention: ..._<YYYYMMDD>.tif
                vhr_date = s2_rast_list[0].split("_")[-1].split(".")[0]
                latlon = torch.as_tensor(self.get_center_long_lat(s2_rast_list[0]), dtype=torch.float)

            if self.sen1_dir_path is not None and self.sen2_dir_path is None:
                sen1 = [self.read_img(s1, self.sen1_channels) for s1 in s1_rast_list]
                vhr_date = s1_rast_list[0].split("_")[-1].split(".")[0]
                all_dates = [self.extract_date(fname) for fname in s1_rast_list]

            if self.sen2_dir_path is not None and self.sen1_dir_path is None:
                sen2 = [self.read_img(s2, self.sen2_channels) for s2 in s2_rast_list]
                vhr_date = s2_rast_list[0].split("_")[-1].split(".")[0]
                all_dates = [self.extract_date(fname) for fname in s2_rast_list]
                interpolation_ = pd.read_csv(list(s2_tile.glob("*.txt"))[0])
                
            # --- Insert missing monthly steps (project-specific: every 2 months on the 1st) ---
            # This creates "pseudo" zero rasters for missing expected dates so time spacing is consistent.
            if len(all_dates) > 0:
                min_date = min(all_dates)
                max_date = max(all_dates)

                year_seq = list(range(int(min_date[:4]), int(max_date[:4]) + 1))
                if int(min_date[4:6]) % 2 ==0:
                    month_seq = ["02","04","06","08","10","12"]
                else:
                    month_seq = ["01","03","05","07","09","11"]
                date_outs = [f"{y}{m}01" for y in year_seq for m in month_seq]
                date_outs = [x for x in date_outs if x >= min_date and x < max_date]

                missing_dates = sorted(list(set(date_outs) - set(all_dates)))
                missing_id = [i for i, e in enumerate(date_outs) if e in missing_dates]

                if len(missing_id) > 0:
                    pseudo_sen1 = torch.zeros_like(sen1[0]) if sen1 is not None else None
                    pseudo_sen2 = torch.zeros_like(sen2[0]) if sen2 is not None else None

                    for idx in sorted(missing_id):
                        d_str = date_outs[idx]
                        all_dates.insert(idx, d_str)
                        if sen1 is not None:
                            sen1.insert(idx, pseudo_sen1)
                        if sen2 is not None:
                            sen2.insert(idx, pseudo_sen2)

            # Keep only the most recent ts_length steps
            sen1 = sen1[-int(self.ts_length):] if sen1 is not None else None
            sen2 = sen2[-int(self.ts_length):] if sen2 is not None else None
            all_dates = all_dates[-int(self.ts_length):] if all_dates is not None else None
            interpolation_ = interpolation_.astype({"date": "str"}) if interpolation_ is not None else None
            interpolation_ = interpolation_[interpolation_['date'].isin(all_dates)]["interpolated"].tolist() if interpolation_ is not None else None
            

            # Compute date deltas to VHR date (used later for Galileo temporal features)
            if (sen1 is not None or sen2 is not None) and len(all_dates) > 0:
                
                days_difference, months_difference, sen_dates, _ = self.read_dates(all_dates, vhr_date)

            # Convert from list-of-tensors -> (T,C,H,W)
            sen1 = torch.stack(sen1, dim=0) if sen1 is not None else None
            sen2 = torch.stack(sen2, dim=0) if sen2 is not None else None
            
            interpolation_ = torch.tensor(interpolation_).float() if interpolation_ is not None else None

            # --- ERA5 (tabular time series per tile) ---
            # Reads t2m and tp CSVs, aligns to selected all_dates, normalizes by mean/std, shape => (2,T)
            if self.era5_dir_path is not None and all_dates:
                ad = set(all_dates)

                t2m_tile = pd.read_csv((self.era5_dir_path / "t2m" / (tile + ".csv")).as_posix())
                t2m_tile["new_date"] = [d + "01" for d in t2m_tile["date"].str.replace("-", "").tolist()]
                t2m_tile_vals = t2m_tile[t2m_tile["new_date"].isin(ad)].t2m.values.tolist()

                tp_tile = pd.read_csv((self.era5_dir_path / "tp" / (tile + ".csv")).as_posix())
                tp_tile["new_date"] = [d + "01" for d in tp_tile["date"].str.replace("-", "").tolist()]
                tp_tile_vals = tp_tile[tp_tile["new_date"].isin(ad)].tp.values.tolist()

                ERA5_SHIFT_VALUES = torch.as_tensor(self.norm_dict["era5"]["mean"], dtype=torch.float32)[:, None]
                ERA5_DIV_VALUES = torch.as_tensor(self.norm_dict["era5"]["sd"], dtype=torch.float32)[:, None]
                era5 = torch.as_tensor(np.array([t2m_tile_vals, tp_tile_vals]), dtype=torch.float)
                era5 = (era5 - ERA5_SHIFT_VALUES) / ERA5_DIV_VALUES

            # --- SRTM (static raster) ---
            # Reads 2-band raster and center-crops to (10,10) (project-specific).
            if self.srtm_dir_path is not None:
                srtm = self.read_img((self.srtm_dir_path / f"{tile}.tif").as_posix(), [1, 2])  # (2,H,W)
                SRTM_SHIFT_VALUES = torch.as_tensor(self.norm_dict["srtm"]["mean"], dtype=torch.float32)[:, None, None]
                SRTM_DIV_VALUES = torch.as_tensor(self.norm_dict["srtm"]["sd"], dtype=torch.float32)[:, None, None]
                
                srtm = (srtm - SRTM_SHIFT_VALUES) / SRTM_DIV_VALUES

            # --- VHR mask ---
            if self.vhr_msk_dir_path is not None:
                vhr_msk_pth = self.vhr_msk_dir_path / f"{tile}.tif"
                if vhr_msk_pth.exists():
                    vhr_msk = self.read_msk(vhr_msk_pth.as_posix())  # (K,H,W)

            # Pad and normalize VHR image for U-Net compatibility
            if vhr_img is not None:
                vhr_img = self.pad_to_multiple_of_32(vhr_img)
                vhr_img = self.min_max_normalize(
                    vhr_img, self.norm_dict["vhr"]["q_low"], self.norm_dict["vhr"]["q_hi"]
                ).clamp(0, 1)

            # Determine current time-series length (before padding)
            if sen2 is not None:
                T_length = sen2.shape[0] if sen2.ndim == 4 else 0
            elif sen1 is not None:
                T_length = sen1.shape[0] if sen1.ndim == 4 else 0

            # Number of missing timesteps to pad up to ts_length
            ts_miss_steps = max(self.ts_length - T_length, 0)

            # --- Normalize Sentinel-1 and pad time dimension ---
            if sen1 is not None:
                sen1 = torch.as_tensor(sen1, dtype=torch.float)  # (T,C,H,W)
                sen1 = sen1.clip(-25.0, 25.0)
                sen1 = (sen1 - self.S1_MEAN) / self.S1_STD

                if ts_miss_steps > 0:
                    sen1_pad = torch.zeros_like(sen1)[:ts_miss_steps, ...]
                    sen1 = torch.cat([sen1, sen1_pad], dim=0).clone()
                    T_length = sen1.shape[0]

            # --- Normalize Sentinel-2 and pad time dimension ---
            if sen2 is not None:
                sen2 = torch.as_tensor(sen2, dtype=torch.float)  # (T,C,H,W)
                sen2 = (sen2 - self.S2_MEAN) / self.S2_STD

                if ts_miss_steps > 0:
                    sen2_pad = torch.zeros_like(sen2)[:ts_miss_steps, ...]
                    sen2 = torch.cat([sen2, sen2_pad], dim=0).clone()
                    T_length = sen2.shape[0]

            # Build Galileo month encoding and days-difference tensor (with padding where needed)
            if T_length > 0:
                # Galileo expects months in [0..11]
                months = torch.tensor([int(d[4:6]) for d in all_dates], dtype=torch.long) - 1
                days_difference_t = torch.as_tensor(days_difference.copy(), dtype=torch.float)

                if ts_miss_steps > 0:
                    # Use -1 sentinel for missing dates (project-specific)
                    dates_pad = torch.zeros_like(days_difference_t)[..., :ts_miss_steps] + -1
                    days_difference_t = torch.cat([days_difference_t, dates_pad], dim=0).clone()

            # t_mask marks timesteps where data is "missing" (mean == 0) for either modality
            if sen1 is not None and sen2 is not None:
                m1 = sen1.mean(dim=(1,2,3))
                m2 = sen2.mean(dim=(1,2,3))
                t_mask = ((m1 == 0) | torch.isnan(m1) | (m2 == 0) | torch.isnan(m2)).int()

                sen1_t_mask = ((m1 == 0) | torch.isnan(m1)).int()
                sen1_t_mask = sen1_t_mask if sen1_t_mask is not None else torch.zeros_like(m1).int()

                sen2_t_mask = ((m2 == 0) | torch.isnan(m2)).int()
                sen2_t_mask = sen2_t_mask if sen2_t_mask is not None else torch.zeros_like(m2).int()
                sen1 = torch.nan_to_num(sen1)
                sen2 = torch.nan_to_num(sen2)
            
            elif sen1 is not None and sen2 is None:
                m1 = sen1.mean(dim=(1,2,3))
                sen1_t_mask = ((m1 == 0) | torch.isnan(m1)).int()
                sen1_t_mask = sen1_t_mask if sen1_t_mask is not None else torch.zeros_like(m1).int()
                sen1 = torch.nan_to_num(sen1)
            
            elif sen2 is not None and sen1 is None:
                m2 = sen2.mean(dim=(1,2,3))
                sen2_t_mask = ((m2 == 0) | torch.isnan(m2)).int()
                sen2_t_mask = sen2_t_mask if sen2_t_mask is not None else torch.zeros_like(m2).int()
                sen2 = torch.nan_to_num(sen2)
                
    
            if sen1 is not None and sen2 is not None:
                t_mask = t_mask
            
            elif sen1 is not None and sen2 is None:
                t_mask = sen1_t_mask 
            
            elif sen2 is not None and sen1 is None:
                t_mask = sen2_t_mask

            # Determine spatial dims from available modalities; fall back to dummy tensors if missing
            if sen1 is not None:
                D, _, H, W = sen1.shape
            if sen2 is not None:
                D, _, H, W = sen2.shape
            else:
                D, H, W = 10, 10, 10

            # ---------------- Augmentations ----------------
            probs = 0  # track whether geometric augmentation fired (used to decide additional mask dropouts)

            if self.use_augmentations:
                
                # Use pseudo tensors when a modality is absent, so we can apply the same geometric ops safely
                pseudo_vhr = vhr_img if vhr_img is not None else torch.rand(len(self.vhr_channels), 512, 512)
                pseudo_msk = vhr_msk if vhr_msk is not None else torch.rand(self.num_classes, 500, 500)
                pseudo_srtm = srtm if srtm is not None else torch.rand(2, H, W)
                pseudo_sen1 = sen1 if sen1 is not None else torch.rand(D, len(self.sen1_channels), H, W)
                pseudo_sen2 = sen2 if sen2 is not None else torch.rand(D, len(self.sen2_channels), H, W)

                # Kornia expects image-like tensors; flatten (T,C,H,W) into (T*C,H,W) for geometric transforms
                D, C, H, W = pseudo_sen2.shape
                sen2_T = pseudo_sen2.view(D * C, H, W)
                D_, C_, H_, W_ = pseudo_sen1.shape
                sen1_T = pseudo_sen1.view(D_ * C_, H_, W_)

                # Apply consistent geometric flips to: VHR, S1(flat), S2(flat), SRTM, mask
                vhr_img_aug, sen1_T_aug, sen2_T_aug, pseudo_srtm_aug, vhr_msk_aug = self.augmentations[1](
                    pseudo_vhr, sen1_T, sen2_T, pseudo_srtm, pseudo_msk
                )

                # Write back only modalities that are actually present
                if vhr_img is not None:
                    vhr_img = vhr_img_aug.clone()
                if sen1 is not None:
                    sen1 = sen1_T_aug.view(D_, C_, H_, W_).clone()
                if sen2 is not None:
                    sen2 = sen2_T_aug.view(D, C, H, W).clone()
                if srtm is not None:
                    srtm = pseudo_srtm_aug.clone()

                vhr_msk = vhr_msk_aug.clone()

                # probs==1 if any geometric transform was applied (Kornia internal params)
                probs = any([(parm[1]["batch_prob"] > 0).numpy().tolist()[0] for parm in self.augmentations[1]._params]) * 1

            # ---------------- Construct Galileo input ----------------
            # construct_galileo_input expects data in (H,W,T,C) for spatiotemporal tensors.
            # Optional VI computation (later injected into Galileo input)
            if sen2 is not None and self.add_vi:
                vi_t = self.compute_vi(sen2, self.add_vi).permute(1, 2, 0)  # (H,W,T)
                
            if sen2 is not None or sen1 is not None:
                sen1_t = sen1.permute((2, 3, 0, 1)).clone() if sen1 is not None else None
                sen2_t = sen2.permute((2, 3, 0, 1)).clone() if sen2 is not None else None
                era5_t = era5.permute(1, 0).unsqueeze(0).clone() if era5 is not None else None  # (1,T,2)
                srtm_t = srtm.permute(1, 2, 0).clone() if srtm is not None else None           # (H,W,2)


                space_time_x = torch.zeros((H,W,T_length,13))
                space_x = torch.zeros((H,W,16)) #SRTM are [...,0:1]
                time_x = torch.zeros((T_length,6)) #ERA5 are [...,0:1]
                static_x = torch.zeros((18)) #x,y are [...,1:3]


                space_time_x[...,:2] = sen1_t if sen1_t is not None else 0
                space_time_x[...,1:11] = sen2_t if sen2_t is not None else 0  
                space_time_x[...,-1] = vi_t if vi_t is not None else 0   

                space_x[...,:2] = srtm_t if srtm_t is not None else 0 

                time_x[...,:2] = era5_t if era5_t is not None else 0 

                static_x[...,1:4] = self.to_cartesian(latlon[0], latlon[1]) if latlon is not None else 0 


                
                #Masks for Galileo modalities
                space_time_mask = (
                        t_mask.float()
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .unsqueeze(-1)
                        .expand(H, W, -1, 7)
                        .clone()
                    )
                space_mask = torch.ones((H, W, 3), dtype=torch.float32) #SRTM is [...,0]
                time_mask = torch.ones((T_length, 3), dtype=torch.float32) #ERA5 is [...,0]
                static_mask = torch.ones((4), dtype=torch.float32) #x,y,z are [...,1]

                space_time_mask[...,0] = space_time_mask[...,0] if sen1_t is not None else 1
                space_time_mask[...,1:7] = space_time_mask[...,1:7] if sen2_t is not None else 1  
                space_time_mask[...,-1] = space_time_mask[...,-1] if vi_t is not None else 1 

                space_mask[...,0] = 0 if srtm_t is not None else 1

                time_mask[...,0] = 0 if era5_t is not None else 1

                static_mask[1] = 0 if latlon is not None else 1

                galileo_input = (
                        space_time_x.float(),
                        space_x.float(),
                        time_x.float(),
                        static_x.float(),
                        space_time_mask.float(),
                        space_mask.float(),
                        time_mask.float(),
                        static_mask.float(),
                        months.long(),
                    )

                # Explicitly mark padded tail steps as masked
                if ts_miss_steps > 0:
                    space_time_mask[:, :, -ts_miss_steps:, :] = 1.0
                    #time_mask[-ts_miss_steps:, :] = 1.0

                    # Temporal augmentation: random channel dropout applied to mask tensor when no geom aug happened
                if self.use_augmentations and probs == 0:
                    s_t_m = space_time_mask.permute((3, 2, 0, 1))
                    
                    r = torch.rand(1, device=s_t_m.device).item()
                    
                    if r < 0.25 and interpolation_ is not None:
                        
                        s_t_m = (
                                interpolation_.float()
                                .unsqueeze(0)
                                .unsqueeze(0)
                                .unsqueeze(-1)
                                .expand(H, W, -1, 7)
                            )  # Let the model knows which time steps are interpolated
                        space_time_mask[:] = s_t_m[:]
                    elif r < 0.50:
                        s_t_m = self.augmentations[2](s_t_m)
                        s_t_m = s_t_m.permute((2, 3, 1, 0))
                        space_time_mask[:] = s_t_m[:]
                    else:
                        _ = space_time_mask
                        
                # Spectral augmentation: random channel dropout on VHR if no geom aug happened
                if self.use_augmentations and probs == 0:
                    if vhr_img is not None:
                        vhr_img = self.augmentations[0](vhr_img)

                # ---------------- Build satellite supervision label ----------------
                if self.sat_classes == 1 and vhr_msk is not None and galileo_input is not None:
                    # Downsample VHR to Sen resolution
                    # Binary label: any non-background pixel => 1
                    bin_sen = torch.where(vhr_msk.argmax(dim=0) > 0, 1, 0).unsqueeze(dim=0)
                    sen_label = self.downsample_labels_soft(bin_sen, 50,50)
                
                elif self.sat_classes == self.num_classes:
                    # Multiclass label matches one-hot VHR mask
                    sen_label = self.downsample_labels_soft(vhr_msk, 50,50)

            

            # ---------------- Output dict ----------------
            out_dict = {
                "img": vhr_img if vhr_img is not None else None,
                "msk": vhr_msk if vhr_msk is not None else None,
                "img_pth": vhr_msk_pth.as_posix() if vhr_msk_pth is not None else None,
                "galileo_input": galileo_input if galileo_input is not None else None,
                "sen_dates": days_difference_t if T_length > 0 else None,
                "sen_labels": sen_label if sen_label is not None else None,
            }

            # print(f"""
            # tile: {tile}
            #     vhr_img: {vhr_img.dtype if vhr_img is not None else None}
            #     vhr_msk: {vhr_msk.dtype if vhr_msk is not None else None}
            #     galileo_input: {[x.dtype for x in galileo_input] if galileo_input is not None else None}
            #     sen_dates: {days_difference_t.dtype if T_length > 0 else None}
            #     sen_label: {sen_label.dtype if sen_label is not None else None}
            #     """)

            # Remove keys whose value is None (so downstream code can rely on key presence)
            out_dict = {k: v for k, v in out_dict.items() if v is not None}
        except Exception as e:
            print(f"[{tile}] write error: {e}")

        
        return out_dict



class VhrSenDataModule(pl.LightningDataModule):
    """
    Lightning DataModule that instantiates VhrSenDatasetP for each split.

    Expects config to contain:
    - path_metadata: CSV path with columns at least: ["tile_name", "split"]
      where split is one of {"train","validation","test"}.
    - vhr_img_dir_path, vhr_msk_dir_path (optional)
    - sen1_dir_path, sen2_dir_path (optional)
    - era5_dir_path, srtm_dir_path (optional)
    - batch sizes, num_workers, and various channel/time settings
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Metadata defines which tiles belong to which split
        self.dataset_metadata = pd.read_csv(self.config["path_metadata"])
        self.splits = self.dataset_metadata["split"].unique().tolist()

    def setup(self, stage=None):
        """
        Create datasets for each split that exists in metadata.
        We disable augmentations for validation/test for deterministic evaluation.
        """

        if "train" in self.splits:
            self.tile_list = self.dataset_metadata[self.dataset_metadata["split"] == "train"].tile_name.tolist()
            self.train_dataset = VhrSenDataset(
                tile_list=self.tile_list,
                config=self.config
            )

        if "validation" in self.splits:
            self.tile_list = self.dataset_metadata[self.dataset_metadata["split"] == "validation"].tile_name.tolist()
            self.config["use_augmentations"] =False
            self.val_dataset = VhrSenDataset(
                tile_list=self.tile_list,
                config=self.config
            )

        if "test" in self.splits:
            self.tile_list = self.dataset_metadata[self.dataset_metadata["split"] == "test"].tile_name.tolist()
            self.config["use_augmentations"] =False
            self.test_dataset = VhrSenDataset(
                config=self.config
            )
        else:
            self.tile_list = self.dataset_metadata[self.dataset_metadata["split"] == "validation"].tile_name.tolist()
            self.config["use_augmentations"] =False
            self.test_dataset = VhrSenDataset(
                tile_list=self.tile_list,
                config=self.config
            )
            

    def train_dataloader(self):
        """Training DataLoader (shuffled, drop_last=True for stable batch shapes)."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.config["train_batch_size"],
            shuffle=True,
            num_workers=self.config["num_workers"],
            persistent_workers=False,
            pin_memory=False,
            drop_last=True,
          
        )

    def val_dataloader(self):
        """Validation DataLoader (no shuffle, keep all samples)."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.config["val_batch_size"],
            shuffle=False,
            num_workers=self.config["num_workers"],
            persistent_workers=False,
            pin_memory=False,
            drop_last=False,
           
        )

    def test_dataloader(self):
        """Test DataLoader (no shuffle, keep all samples)."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.config["val_batch_size"],
            shuffle=False,
            num_workers=self.config["num_workers"],
            persistent_workers=False,
            pin_memory=False,
            drop_last=False,
            
        )


