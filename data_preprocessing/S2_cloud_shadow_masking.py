from pathlib import Path
import numpy as np
import xarray as xr
import rioxarray
import rasterio
from omnicloudmask import predict_from_array
from multiclean import clean_array
from tqdm import tqdm
from joblib import Parallel, delayed
import os
xr.set_options(use_new_combine_kwarg_defaults=True)
import pandas as pd

##----- Helpers
def read_img(raster_file: str, channels: list) -> np.ndarray:
    with rasterio.open(raster_file) as src_img:
        src_transform = src_img.transform
        src_crs = src_img.crs
        array = src_img.read(channels)
    return array, src_crs, src_transform
    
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
        
def zarr_to_tiff(tile):
    scene_paths = tile
    tile_dir_out_name = f"{(tile.name).replace('.zarr','')}"
    ad = tile_dir_out_name[-8:]
    tile_dir_out_name = tile_dir_out_name[:11]
    sen2_out_dir = pth_out / tile_dir_out_name
    sen2_out_dir.mkdir(parents=True, exist_ok=True)
    ds = xr.open_zarr(scene_paths.as_posix())
    da = ds.isel(time=(ds['s2:high_proba_clouds_percentage'] <= NB_CC).values)

    if sen2_out_dir.exists():
        existing_files = [p.name[:8] for p in sen2_out_dir.glob("*.tif")]
        c_dates = np.char.replace(np.datetime_as_string(ds.time.values, unit="D"), "-", "").tolist()
        subset_dates = [True if x not in existing_files else False for x in c_dates]
        ds = ds.isel(time = subset_dates)

    if len(ds.time) == 0:
        return(print(f"File already in disk: {tile.name}"))
    
    cutoff = np.datetime64(BASELINE_CUTOFF)  
    after_cutoff = (da['time'] > cutoff)   
    mask_time = after_cutoff.broadcast_like(da)  
    mask_value = da >= BASELINE_OFFSET
    
    data_harmonized = (xr.where(mask_time & mask_value, da - BASELINE_OFFSET, da))
    
    da = data_harmonized.assign_coords(date=data_harmonized.time.dt.floor("D")).chunk({"time": -1}).compute()
    da = da.fillna(0).rio.write_crs("EPSG:25832")
    
    
    for t in range(len(da.indexes['time'])):
        try:
            da_t = da.isel(time=t) 
            date_str = pd.Timestamp(da_t.time.values).strftime('%Y%m%d')
            mgrs = da_t["s2:mgrs_tile"].values.tolist()
            file_out = sen2_out_dir / f"{date_str}_S2L2A_{ad}_{mgrs}.tif"
            da_t.to_array().squeeze().compute().rio.to_raster(file_out)
           
            
            if file_out.exists():
                written.append(str(file_out))
            else:
                raise RuntimeError("to_raster returned but file not found")
        except Exception as e:
            msg = f"{t}: {e}"
            print(f"[{tile}] write error: {msg}")
            errors.append(msg)
            
            
##---Convert zarr to GeoTiff before cloud masking

NB_CC = 100.0 # We used all available images
pth_out = Path('./data/sen2_tiffs')
pth_in = Path("./data/sen2_pc_zarr")
tile_names = list(pth_in.glob("*32*"))

written = []
errors = []
skipped_existing=[]

###-- Run Preprocessing (Jupiter Notebook)
results = Parallel(n_jobs=4)(
    delayed(zarr_to_tiff)(t) for t in tqdm(tile_names)
)

##--- Apply OmniCloudMask

pth_sen2 =Path("./data/sen2_tiffs")
pth_cloud_mask =Path("./data/ocm_cloud_masks2")
pth_out = Path("./data/sen2_masked")
pth_out.mkdir(parents=True, exist_ok=True)
sen2_channels = list(range(1,11))
cloud_prob = 0.1
tile_names = list(reversed(list(pth_sen2.glob("*32*"))))

###--- Run the cloud masking model

for tile in tqdm(tile_names):
    scene_paths = list((pth_sen2/tile).glob("*.tif"))
    scene_paths = [x for x in scene_paths if "OCM" not in x.name]
    output_dir = pth_out/tile.name
    output_dir.mkdir(parents=True, exist_ok=True)
    for pth_img in scene_paths:
        scene_path = pth_img
        cloud_msk_pth = pth_cloud_mask/pth_img.name 
        out_path = (scene_path.as_posix()).replace(pth_sen2.as_posix(), pth_out.as_posix())
        if Path(out_path).exists():
            continue

        img, src_crs, src_transform = read_img(scene_path.as_posix(), channels= sen2_channels)
        cloud_msk_pth = pth_cloud_mask/tile.name
        cloud_msk_pth.mkdir(parents=True, exist_ok=True)
        
        cloud_msk_pth=cloud_msk_pth/pth_img.name 
        
        input_array = img[[3, 2, 7],...]
        cloud_pred = predict_from_array(input_array, 
                        patch_size = 257, 
                                patch_overlap=64, 
                                inference_device="cuda:1", 
                                inference_dtype = "fp16",
                                no_data_value=0, 
                                batch_size = 1, 
                            export_confidence=False)
        
        x_cleaned = clean_array(
        cloud_pred[0,...],
            class_values=[0, 1, 2, 3],
            smooth_edge_size=2,     # kernel width, larger value increases smoothness
            min_island_size=100,    # remove components with area < 100
            connectivity=8,         # 4 or 8
            max_workers=4,
            fill_nan=False          # enable/disable the filling of nan values in input array
        )
        
        img_masked = img * np.where(x_cleaned>0, 0,1)

        save_raster(
        out_path = out_path,
        raster_to_save= img_masked,
        src_transform=src_transform,
        src_crs=src_crs
        )

        save_raster(
        out_path = cloud_msk_pth,
        raster_to_save= x_cleaned[np.newaxis,...],
        src_transform=src_transform,
        src_crs=src_crs
        )

