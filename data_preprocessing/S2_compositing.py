import pandas as pd
import numpy as np
import datetime
from pathlib import Path
import datetime
import rasterio
import geopandas as gpd
from typing import List
from tqdm import tqdm

##-- Helpers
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

def interp_nan(a):
    n = a.shape[0]
    x = np.arange(n)

    out = a.copy()
    flat = out.reshape(n, -1)  

    for j in range(flat.shape[1]):
        y = flat[:, j]
        good = ~np.isnan(y)

        if good.sum() == 0:
            continue
        elif good.sum() == 1:
            flat[:, j] = y[good][0]
        else:
            flat[:, j] = np.interp(x, x[good], y[good])

    return flat.reshape(a.shape)

def s2_composite_tilling(t):
    dop_frame_path = input_sen_dop_tiles[t]
    dop_frame_name=dop_frame_path.name
    
    c_tile_centers = tile_grid_filtered[tile_grid_filtered["tile_name"].str.contains(dop_frame_name, case=False, na=False)]
    
    input_sen_dop_tile_file_paths = [x  for x in dop_frame_path.glob(f"*{search_pattern}")]
    input_sen_dop_tile_files = [x.name.replace(".tif","").split("_")[0] for x in input_sen_dop_tile_file_paths]
    
    input_dates = pd.DataFrame({"input_dates":pd.to_datetime(input_sen_dop_tile_files), 
                                "file_path":[x.as_posix() for x in input_sen_dop_tile_file_paths]})
    input_dates["period"] = (
                input_dates["input_dates"].dt.to_period("M")
                .apply(lambda p: f"{p.year}-{( (p.month - 1)//2 )*2 + 1:02d}")
            )
    grouped_files = input_dates.groupby("period")["file_path"].apply(list)
    

    reduced_stack = []
    stack_dates= []
    ref_file_list = [] 
    clear_px_perc_l = []
    clear_px_perc_d = []
    
    
    try:
        for m,fp in grouped_files.items():
            input_images = []
            clear_px_perc_ = []
            
            
            
            for f in fp:
                img = read_img(f,channels)
                img = np.where(img == 0, np.nan, img)
                clear_px = np.where(img[0,...] > 0)[0].shape[0]
                h,w = img[0,...].shape
                clear_px_perc = clear_px /(h*w)
                clear_px_perc_.append(clear_px_perc)
                if clear_px_perc >= clear_fraction:
                    input_images.append(img)
            clear_px_perc_l.append(clear_px_perc_)
            if len(input_images) > 0:
                if len(input_images) == 1:
                    reduced_=input_images[0]
                    reduced_stack.append(reduced_)
                    stack_dates.append(f"{m.replace('-','')}01")
                    ref_file_list.append(f)
                else:
                    img_stack = np.stack(input_images, axis=0)
                    reduced_=np.nanmedian(img_stack, axis=0)            
                    reduced_stack.append(reduced_)
                    stack_dates.append(f"{m.replace('-','')}01")
                    ref_file_list.append(f)
        reduced_stack=np.stack(reduced_stack, axis= 0)
        non_filled_ref = reduced_stack[:,0,...]
        non_filled_ref = [non_filled_ref[x] for x in range(non_filled_ref.shape[0])]
        filled = interp_nan(reduced_stack)
        reduced_stack = [reduced_stack[x] for x in range(filled.shape[0])]
        out_count=0

        for i in range(len(c_tile_centers)):
            clear_px_perc_0 = []
            dates_ = []
            int_ = []
            tile, xy, ad = c_tile_centers.iloc[i].tile_name, c_tile_centers.iloc[i].centroids, c_tile_centers.iloc[i].acquisition_date
            x,y=xy[0],xy[1]
            tem_pth = (out_path / tile).resolve()
            int_ = []
            
            
            for date_str, arr,ref_file, ref_int in zip(stack_dates, reduced_stack, ref_file_list, non_filled_ref):
                with rasterio.open(ref_file) as ref_src:
                    ref_transform = ref_src.transform
                    ref_crs = ref_src.crs
                rows, cols = rasterio.transform.rowcol(ref_transform, x, y)
                sen_cropped = crop_sen_to_dop_patch(arr, 10, rows, cols)
                ref_int = np.where(np.isnan(crop_sen_to_dop_patch(ref_int, 10, rows, cols).mean()),1,0).tolist()
                sen_cropped = sen_cropped.astype(np.int16)
                out_file = f"{tem_pth.as_posix()}/{date_str}_{save_pattern}_{ad}.tif"
                clear_px = np.where(sen_cropped[0,...] > 0)[0].shape[0]
                h,w = sen_cropped[0,...].shape
                clear_px_perc = clear_px /(h*w)
                clear_px_perc_0.append([date_str,clear_px_perc])
                
                int_.append(ref_int)
                
                if clear_px_perc >= dop_clear_fraction:
                    tem_pth.mkdir(parents=True, exist_ok=True)
                    out_count=+1
                    save_cropped_raster(out_file, sen_cropped, ref_transform, ref_crs, rows, cols, 10)
            clear_px_perc_d.append([tile, clear_px_perc_0])
            
            pd.DataFrame({"date": stack_dates, "interpolated": int_}).to_csv(tem_pth/"interpolation_.txt")
        return (clear_px_perc_d)
        
    except Exception as e:
        return (dop_frame_name, f"error: {e}")
            
        

##--- Create 2-months composites

###--- User I/O

p=0.5 # quatile

clear_fraction = 0.0
dop_clear_fraction=1.0

out_path = Path(".data/sen2")
metadata = pd.read_csv("./data/metadata/fold_1.csv")
metadata=metadata[["tile_name", "split", "acquisition_date"]]
tile_grid = gpd.read_file("./data/metadata/tile_boxes_updated.gpkg")

input_sen2_path = Path("./data/sen2_masked/")
input_sen2_dop_tiles = [x for x in input_sen2_path.glob("32*")] #
sen2_channels=list(range(1,11))

###--- Load metadata and filter
tile_list= metadata["tile_name"].values.tolist()
tile_grid_filtered = tile_grid[tile_grid["tile_name"].isin(tile_list)]
tile_grid_filtered=tile_grid_filtered.merge(metadata, on="tile_name")
###--- Calculate centroids
tile_grid_filtered["centroids"]=tile_grid_filtered.centroid.get_coordinates().values.tolist()

##--- Run S2 Compositing with missing values filling
results = Parallel(n_jobs=int(os.getenv('SLURM_JOB_CPUS_PER_NODE'))-4)(
    delayed(s2_composite_tilling)(t) for t in tqdm(range(len(input_sen_dop_tiles)))
)