from pathlib import Path
import numpy as np
import xarray as xr
import rioxarray
import rasterio
from tqdm import tqdm
from joblib import Parallel, delayed
import os
xr.set_options(use_new_combine_kwarg_defaults=True)
import pandas as pd
import geopandas as gpd
from typing import List


##--- Helpers
def read_img(raster_file: str, channels: List[int]) -> np.ndarray:
        with rasterio.open(raster_file) as src_img:
            array = src_img.read(channels)
        return array

def crop_sen_to_dop_patch(sen_img: np.ndarray, width_px: int = 10, row: int=0, col:int = 0):
    
    pxl = width_px/2
    return sen_img[...,
                   row-int(pxl):row+int(pxl),
                   col-int(pxl):col+int(pxl)]


def save_cropped_raster(out_path: str,
                        cropped: np.ndarray,
                        src_transform: rasterio.transform.Affine,
                        src_crs,
                        row_center: int,
                        col_center: int,
                        width_px: int):
    half = int(width_px/2)
    row0 = row_center - half
    col0 = col_center - half
    new_transform = src_transform * rasterio.transform.Affine.translation(col0, row0)

    profile = {
        "driver": "GTiff",
        "height": cropped.shape[-2],
        "width":  cropped.shape[-1],
        "count":  cropped.shape[0],
        "dtype":  cropped.dtype,
        "crs":    src_crs,
        "transform": new_transform,
        "compress": "deflate"
    }

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(cropped)

def to_linear(x): return 10.0 ** (x / 10.0)
def to_db(x):     return 10.0 * np.log10(x)
    
def sen1_zarr_to_tiff(tile):
    scene_paths = tile
    tile_dir_out_name = f"{(tile.name).replace('.zarr','')}"
    ad = tile_dir_out_name[-8:]
    tile_dir_out_name = tile_dir_out_name[:11]
    sen1_out_dir = pth_out / tile_dir_out_name
    sen1_out_dir.mkdir(parents=True, exist_ok=True)
    da = xr.open_zarr(scene_paths.as_posix())
    

    if sen1_out_dir.exists():
        existing_files = [p.name[:8] for p in sen1_out_dir.glob("*.tif")]
        c_dates = np.char.replace(np.datetime_as_string(da.time.values, unit="D"), "-", "").tolist()
        subset_dates = [True if x not in existing_files else False for x in c_dates]
        da = da.isel(time = subset_dates)
    
    da = da.fillna(0).rio.write_crs("EPSG:25832")
    
    
    for t in range(len(da.indexes['time'])):
        try:
            da_t = da.isel(time=t) 
            date_str = pd.Timestamp(da_t.time.values).strftime('%Y%m%d')
            mgrs = da_t['sat:absolute_orbit'].values.tolist()
            file_out = sen1_out_dir / f"{date_str}_RTC_{ad}_{mgrs}.tif"
            da_t.to_array().squeeze().compute().rio.to_raster(file_out)
           
            
            if file_out.exists():
                written.append(str(file_out))
            else:
                raise RuntimeError("to_raster returned but file not found")
        except Exception as e:
            msg = f"{t}: {e}"
            print(f"[{tile}] write error: {msg}")
            errors.append(msg)
            
            
def sen1_bimonth_tiler(t):
    dop_frame_path = input_sen_dop_tiles[t]
    dop_frame_name=dop_frame_path.name
    
    #Filter dop tile names based on the selected Sentinel folder 
    c_tile_centers = tile_grid_filtered[tile_grid_filtered["tile_name"].str.contains(dop_frame_name, case=False, na=False)]
    
    #Lists all tiffs in the Sentinel directory
    input_sen_dop_tile_file_paths = [x  for x in dop_frame_path.glob(f"*{search_pattern}")]
    input_sen_dop_tile_files = [x.name.replace(".tif","").split("_")[0] for x in input_sen_dop_tile_file_paths]
    
    # Calculate two months composites and crop them to the dop tile size
    
    
    # Convert input dates to 2M periods and group the file paths
    input_dates = pd.DataFrame({"input_dates":pd.to_datetime(input_sen_dop_tile_files), 
                                "file_path":[x.as_posix() for x in input_sen_dop_tile_file_paths]})
    input_dates["period"] = (
                input_dates["input_dates"].dt.to_period("M")
                .apply(lambda p: f"{p.year}-{( (p.month - 1)//2 )*2 + 1:02d}")
            )
    grouped_files = input_dates.groupby("period")["file_path"].apply(list)
    
    # Read the tiffs in and aggragate them
    reduced_stack = []
    stack_dates= []
    ref_file_list = [] 

    try:
        for m,fp in grouped_files.items():
            input_images = []
            
            for f in fp:
                input_images.append(read_img(f,channels))
            img_stack = np.stack(input_images, axis=0)
            if img_stack.min() < 0.0:
                img_stack = to_linear(img_stack)
            reduced_=np.nanmean(img_stack, axis=0)
            #if reduced_.min() > 0.0:
            reduced_stack.append(to_db(reduced_))
            stack_dates.append(f"{m.replace('-','')}01")
            ref_file_list.append(f)
            
        # Crop the aggragated 2 months rasters to each dop size
        
            
        for i in range(len(c_tile_centers)):
            tile, xy, ad = c_tile_centers.iloc[i].tile_name, c_tile_centers.iloc[i].centroids, c_tile_centers.iloc[i].acquisition_date
            x,y=xy[0],xy[1]
            tem_pth = (out_path / tile).resolve()
            tem_pth.mkdir(parents=True, exist_ok=True)
            
            for date_str, arr,ref_file in zip(stack_dates, reduced_stack, ref_file_list):
                with rasterio.open(ref_file) as ref_src:
                    ref_transform = ref_src.transform
                    ref_crs = ref_src.crs
                rows, cols = rasterio.transform.rowcol(ref_transform, x, y)
                sen_cropped = crop_sen_to_dop_patch(arr, 10, rows, cols)
                sen_cropped = sen_cropped.astype(np.float32)
                out_file = f"{tem_pth.as_posix()}/{date_str}_{save_pattern}_{ad}.tif"
                save_cropped_raster(out_file, sen_cropped, ref_transform, ref_crs, rows, cols, 10)
        return (f"Files saved to: {tem_pth.as_posix()}")
        
    except Exception as e:
        return (dop_frame_name, f"error: {e}")
            
            
##--- Convert Zarr to GeoTiff

###--- User I/O
pth_out = Path('./data/sen1_tiffs')
pth_in = Path("./data/sen1_pc_zarr")
tile_names = list(pth_in.glob("*32*"))

###--- Run Preprocessing (Jupiter Notebook)
results = Parallel(n_jobs=4)(
    delayed(sen1_zarr_to_tiff)(t) for t in tqdm(tile_names)
)


##--- Create 2-months composites

###--- User I/O


SUFFIX= 'S1_RTC'
DIRECTION= 'ascending'

search_pattern=f"{SUFFIX}_{DIRECTION}.tif"
save_pattern = search_pattern.replace(".tif", "")

out_path = Path("./data/sen1")
metadata = pd.read_csv("./data/metadata/fold_1.csv")
metadata=metadata[["tile_name", "split", "acquisition_date"]]
tile_grid = gpd.read_file("./data/metadata/tile_boxes_updated.gpkg")

input_path = Path("./data/sen1_tiffs")
input_sen_dop_tiles = [x for x in input_path.glob("32*")]

channels=list(range(1,3))

###---Load metadata and filter
tile_list= metadata["tile_name"].values.tolist()
tile_grid_filtered = tile_grid[tile_grid["tile_name"].isin(tile_list)]
tile_grid_filtered=tile_grid_filtered.merge(metadata, on="tile_name")
###---Calculate centroids
tile_grid_filtered["centroids"]=tile_grid_filtered.centroid.get_coordinates().values.tolist()


###--- Run Compositing (Jupiter Notebook)
results = Parallel(n_jobs=int(os.getenv('SLURM_JOB_CPUS_PER_NODE'))-4)(
    delayed(sen1_bimonth_tiler)(t) for t in tqdm(range(len(input_sen_dop_tiles)))
)