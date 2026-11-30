import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from datetime import datetime
import pandas as pd
import geopandas as gpd
from pathlib import Path
import numpy as np
import xarray as xr
import rioxarray
import rasterio as rio
import rasterio.features
import stackstac
import pystac
import pystac_client
import planetary_computer
from shapely.geometry import mapping

import stackstac
from stackstac.rio_env import LayeredEnv

import traceback
import warnings
warnings.filterwarnings("ignore", category=rio.errors.NotGeoreferencedWarning)

import dask
from dask import delayed
from dask.diagnostics import ProgressBar

from concurrent.futures import ProcessPoolExecutor, as_completed

import sys
import time, random
from tqdm import tqdm

# ------------------ CONFIG ------------------
gdal_env = stackstac.DEFAULT_GDAL_ENV.updated(always={
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_USE_HEAD": "FALSE",
    "GDAL_HTTP_MAX_RETRY": "12",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_TIMEOUT": "60",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_CACHEMAX": 256 ,
    "GDAL_NUM_THREADS": 1,
})
SUFFIX= 'S2L2A' 
BANDS = ['B02','B03','B04','B05','B06','B07','B08', 'B8A','B11','B12','SCL']
MASK_VALUES=[0,1,3,8,9,10,11]
FILL_VALUE = np.nan
TIME_RANGE = "2017-01-01/2023-12-31"
CLOUD_NB = 90
PATCH_CC=50
TARGET_EPSG = 25832
PATCH_W = 256 
BUFF_M = 10  # meters around AOI polygon
WORKERS = 1 
TS_MONTHS=80
BASELINE_CUTOFF = datetime(2022, 1, 25)
BASELINE_OFFSET = 1000


errors_as_nodata = (
    r"HTTP response code: 4\d\d",
    r"HTTP response code: 5\d\d",
    r".*timed out.*",
    r".*connection (reset|aborted|refused).*",
    r".*server busy.*",
    r".*vsicurl.*",
)

tile_grid_deep4dist = gpd.read_file("/data/metadata/dop_grid_pc_download.gpkg")

pth_out = Path('/data/sen2_pc_zarr') 
pth_out.mkdir(parents=True, exist_ok=True)

existing_f = [p.name[:11] for p in pth_out.glob("*.zarr")] 

tile_grid_deep4dist = tile_grid_deep4dist[tile_grid_deep4dist["tile_grid_ids"].isin(existing_f)==False] 

tile_names=tile_grid_deep4dist['tile_grid_ids'].tolist()

print(f"!---- Total tiles to be downloaded: {len(tile_names)} ----!")

dates = pd.to_datetime(tile_grid_deep4dist['erstellung'].astype(str), format='%d.%m.%Y', errors='coerce')
tile_grid_deep4dist['tile_name']=tile_grid_deep4dist['tile_grid_ids']
tile_grid_deep4dist['acquisition_date']=dates.dt.strftime('%Y%m%d')

metadata=tile_grid_deep4dist[['tile_name', 'acquisition_date']]

# ------------------ USER IO ------------------

metadata['search_date_high'] = pd.to_datetime(metadata['acquisition_date'].astype(str), format='%Y%m%d', errors='coerce').dt.strftime('%Y-%m-%d')
metadata['search_date_low'] = (dates - pd.DateOffset(months=TS_MONTHS)).dt.to_period('M').dt.start_time.dt.strftime('%Y-%m-%d')


tile_names = metadata['tile_name'].tolist()


# ------------------ HELPERS ------------------
def crop_sen_to_dop_patch(sen_img: xr.DataArray, x: float, y: float, width_px: int = PATCH_W):
    patch_centroid = sen_img.sel(x=x, y=y, method="nearest")
    patch_centroid = [(patch_centroid.coords["x"].values).tolist(),
                      (patch_centroid.coords["y"].values).tolist()]
    sen_to_dop = np.where((sen_img.x == patch_centroid[0]) & (sen_img.y == patch_centroid[1]))
    sen_to_dop = [x[0] for x in sen_to_dop]
    pxl = width_px/2
    return sen_img[...,
                   sen_to_dop[1]-int(pxl):sen_to_dop[1]+int(pxl),
                   sen_to_dop[0]-int(pxl):sen_to_dop[0]+int(pxl)]


def crop_patch(arr, x, y, width_px=10):
    """
    Crop a width_px x width_px window around (x,y) from an xarray DataArray
    that has dims including 'x' and 'y'. Works for (time,y,x) and (time,band,y,x).
    """
    xv = arr['x'].values
    yv = arr['y'].values
    ix = int(np.argmin(np.abs(xv - x)))
    iy = int(np.argmin(np.abs(yv - y)))
    half = int(width_px // 2)
    xs = slice(max(ix - half, 0), ix - half + width_px)
    ys = slice(max(iy - half, 0), iy - half + width_px)
    return arr.isel(x=xs, y=ys)

def patch_bounds_epsg(cx, cy, patch_w_px, res=10):
    h = 0.5 * patch_w_px * res
    return (cx-h, cy-h, cx+h, cy+h)


def harmonize_arr(arr: np.ndarray, date_key:str):
    """Perform Baseline correction"""
    if datetime.datetime.strptime(date_key, "%Y-%m-%d") > BASELINE_CUTOFF:
        # Handle NaN values to avoid warnings
        valid_mask = ~np.isnan(arr) & (arr >= BASELINE_OFFSET)
        np.subtract(arr, BASELINE_OFFSET, out=arr, where=valid_mask)
    else:
        arr
    return arr

def to_np_dt64_utc_naive(dt):
    ts = pd.to_datetime(dt, utc=True)      # ensure tz-aware UTC
    ts = ts.tz_convert('UTC').tz_localize(None)  # strip tz -> naive UTC
    return ts.to_datetime64()     
    
def process_tile(tile: str) -> dict:
    """Runs the full pipeline for one tile. Returns a small summary dict."""
    
    
    try:
       
        # Recreate STAC client inside the worker (safer than pickling it)
        stac = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
        )

        vhr_date = metadata.loc[metadata['tile_name']==tile, 'acquisition_date'].values[0]
        search_date_low = metadata.loc[metadata['tile_name']==tile, 'search_date_low'].values[0]
        search_date_high = metadata.loc[metadata['tile_name']==tile, 'search_date_high'].values[0]

        TIME_RANGE=f'{search_date_low}/{search_date_high}'

        c_tile = tile_grid_deep4dist[tile_grid_deep4dist['tile_name']==tile]

        out_dir = (pth_out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        
       

        if c_tile.empty:
            return {"tile": tile, "status": "no-geom"}

        aoi = gpd.GeoSeries([c_tile.iloc[0].geometry], crs=tile_grid_deep4dist.crs)
        aoi_centroid_utm_xy = aoi.centroid.get_coordinates().values[0].tolist()
        aoi_buff_wgs84 = aoi.buffer(BUFF_M).to_crs(4326)
        aoi_geom = aoi_buff_wgs84.geometry.iloc[0]
        aoi_coords = (aoi_buff_wgs84.geometry.bounds).values[0].tolist()
        cx, cy = aoi_centroid_utm_xy
        patch_bounds = patch_bounds_epsg(cx, cy, PATCH_W, 10)

        # Search (true intersect)
        search = stac.search(
            collections=['sentinel-2-l2a'],
            datetime=TIME_RANGE,
            intersects=mapping(aoi_geom),
            query={"eo:cloud_cover": {"lt": CLOUD_NB}},
            sortby="datetime",
            limit=100
        )
        
        best = {}  

        for item in search.items():
            mgrs_tile  = item.properties.get("s2:mgrs_tile")
            proc = item.id.split("_")[-1]
            key = (item.datetime, mgrs_tile )
        
            if key not in best or proc > best[key][0]:
                best[key] = (proc, item)
        
        items = [v[1] for v in best.values()]

        req = set(BANDS)
        items_filtered = [it for it in items if req.issubset(set(it.assets.keys()))]
        if len(items_filtered) == 0:
            return {"tile": tile, "status": "no-assets"}

        
        
        items = pystac.ItemCollection(items_filtered)
        items = planetary_computer.sign(items)
        
        if len(items) == 0:
            return {"tile": tile, "status": "no-items"}
            
        file_out = out_dir / f"{tile}_{SUFFIX}_{vhr_date}.zarr"

        ds_disk = None
       
        if file_out.exists():
            ds_disk = xr.open_zarr(file_out.as_posix())
            existing_ids = [str(x ) for x in ds_disk.id.values]
            expected_ids = [s.id for s in items]
            missing_indices = [i for i, d in enumerate(expected_ids) if d not in existing_ids]
            missing_items = [items[i] for i in missing_indices]
            items=pystac.ItemCollection(missing_items)
            if len(items) == 0:
                print(f"Skipping tile [{tile}], all files already in out_dir: {str(out_dir)}")
                return {"tile": tile, "status": "skipped existing files", "out_dir": str(out_dir)}
           
        data = stackstac.stack(
            items,
            assets=BANDS,
            resolution=10,
            fill_value=FILL_VALUE,
            chunksize=PATCH_W,
            epsg=TARGET_EPSG,
            rescale=False,
            bounds=patch_bounds,
            gdal_env=gdal_env,
            errors_as_nodata=errors_as_nodata,
            resampling=rio.enums.Resampling.bilinear
        ).compute()

        try:
            
            print(f"[{tile}] will write [{len(items)}] files to {file_out.as_posix()}")
            if ds_disk is not None:
                ds_disk = ds_disk.to_array().squeeze("variable", drop=True)
                data3 = xr.concat([ds_disk, data], dim="time").sortby("time")               
                
                data3 = data3.to_dataset(name=data3.name or "data").drop_vars("proj:bbox", errors="ignore").to_array().squeeze()
                data3.to_zarr(file_out.as_posix(), mode="w")#, append_dim="time")
                
            else:
                data2 = data.to_dataset(name=data.name or "data").drop_vars("proj:bbox", errors="ignore").to_array().squeeze()
                data2.to_zarr(file_out.as_posix(), mode="w")
            
        except rio.errors.RasterioIOError:
            items = planetary_computer.sign(items)
            
            
            data = stackstac.stack(
                items,
                assets=BANDS,
                resolution=10,
                fill_value=FILL_VALUE,
                chunksize=PATCH_W,
                epsg=TARGET_EPSG,
                rescale=True,
                dtype="float32",
                bounds=patch_bounds,
                gdal_env=gdal_env,
                errors_as_nodata=errors_as_nodata,
            ).compute()

            if ds_disk is not None:
                ds_disk = ds_disk.to_array().squeeze("variable", drop=True)
                data3 = xr.concat([ds_disk, data], dim="time").sortby("time")               
                
                data3 = data3.to_dataset(name=data3.name or "data").drop_vars("proj:bbox", errors="ignore").to_array().squeeze()
                data3.to_zarr(file_out.as_posix(), mode="w")
                
            else:
                data2 = data.to_dataset(name=data.name or "data").drop_vars("proj:bbox", errors="ignore").to_array().squeeze()
                data2.to_zarr(file_out.as_posix(), mode="w")
       
        


        return {
            "tile": tile,
            "status": "OK",
            "out_dir": str(out_dir),
        }

    except Exception as e:
        print(f"[{tile}] ERROR: {e}", flush=True)
        traceback.print_exc()
        return {"tile": tile, "status": f"failed: {e}"}


# substrings that usually mean a transient network/storage hiccup
TRANSIENT_PATTERNS = (
    "http response code: 5", "http response code: 429",
    "timed out", "timeout", "temporar", "server busy",
    "connection reset", "connection aborted", "connection refused",
    "ssl", "tls", "vsicurl", "gdalhttp",
    "not recognized as being in a supported file format",
)

def _is_transient(msg: str) -> bool:
    m = (msg or "").lower()
    return any(p in m for p in TRANSIENT_PATTERNS)

def run_tile(tile: str, max_retries: int = 3, base_sleep: int = 20, max_sleep: int = 180) -> dict:
    """
    Execute process_tile(tile) with retries on transient errors.
    Sleeps with exponential backoff + jitter between attempts.
    Returns the final process_tile dict plus attempt count.
    """
    
    last = {"tile": tile, "status": "failed: not-started"}

    

    
    for attempt in range(1, max_retries + 2):  # e.g. 3 retries -> up to 4 attempts
        try:
            res = process_tile(tile)
            last = res if isinstance(res, dict) else {"tile": tile, "status": str(res)}
        except Exception as e:
            last = {"tile": tile, "status": f"failed: {e}"}

        status = str(last.get("status", ""))

        # success / acceptable terminal states -> stop
        if status == "ok" or status.startswith(("partial", "skipped")):
            last["attempt"] = attempt
            return last

        # retry only if transient and attempts remain
        if attempt <= max_retries and _is_transient(status):
            delay = min(max_sleep, int(base_sleep * (2 ** (attempt - 1))))
            delay = int(delay * (0.7 + 0.6 * random.random()))  # ±30% jitter
            print(f"[{tile}] transient error on attempt {attempt}/{max_retries+1}: {status} "
                  f"-> sleeping {delay}s before retry")
            time.sleep(delay)
            continue

        # non-transient or out of retries
        last["attempt"] = attempt
        if attempt > max_retries:
            last["status"] = f"failed-after-retries: {status}"
        return last
        

def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["GDAL_NUM_THREADS"] = "1"      # important


def workers_from_slurm(max_cap=8):
    cpt = 1 #int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE"))
    
    cpt = WORKERS if WORKERS < cpt else cpt
    try:
        cpt = int(cpt) if cpt else os.cpu_count() or 1
    except Exception:
        cpt = os.cpu_count() or 1
    n_workers = max(1, min(cpt, max_cap, len(tile_names)))
    return n_workers, 1  # (workers, threads_per_worker)
 
 
if __name__ == "__main__":
    n_workers, tpw = workers_from_slurm()
    max_workers = min(n_workers, len(tile_names), os.cpu_count() or 1)
    print(f"Process pool: {max_workers} workers")

    
    from collections import defaultdict

    results = []
    crash_attempts = defaultdict(int)

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_worker_init) as ex:
        pending = {ex.submit(run_tile, t, 3, 60, 180): t for t in tile_names}

        while pending:
            for f in tqdm(as_completed(list(pending))):
                tile = pending.pop(f)

                try:
                    res = f.result()
                except Exception as e:
                    res = {"tile": tile, "status": f"failed(worker-crash): {e}"}

                status = str(res.get("status", ""))
                print(res)

                # --- handle worker crash ---
                if status.startswith("failed(worker-crash)"):
                    crash_attempts[tile] += 1

                    if crash_attempts[tile] <= MAX_WORKER_CRASH_RETRIES:
                        print(
                            f"[{tile}] worker crashed "
                            f"(attempt {crash_attempts[tile]}/{MAX_WORKER_CRASH_RETRIES}) "
                            f"→ sleeping {RETRY_SLEEP_SECONDS}s then retrying"
                        )
                        time.sleep(RETRY_SLEEP_SECONDS)

                        pending[ex.submit(run_tile, tile, 3, 60, 180)] = tile
                        continue

                    else:
                        res["status"] = "failed-after-worker-crashes"

                results.append(res)


    # optional: write CSV summaries like before
    # (reuse the CSV block you already added)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jobid = os.environ.get("SLURM_JOB_ID", "local")

    # Per-tile results (one row per tile)
    df = pd.DataFrame(results)

    # Ensure expected columns exist
    for col in ["tile", "status", "wrote", "skipped_existing", "errors", "out_dir", "first_file", "attempt"]:
        if col not in df.columns:
            df[col] = pd.NA

    # Output filenames
    per_tile_csv = (pth_out / f"run_results_{jobid}_{ts}.csv").resolve()
    counts_csv   = (pth_out / f"run_counts_{jobid}_{ts}.csv").resolve()

    # Save detailed results
    df.to_csv(per_tile_csv, index=False)

    # Save compact status counts
    counts = (
        df["status"]
        .astype("string")
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="count")
    )
    counts.to_csv(counts_csv, index=False)

    print(f"\nSaved per-tile summary to: {per_tile_csv}")
    print(f"Saved status counts to:    {counts_csv}")
    
    ok = (df["status"] == "ok").sum()
    failed = df["status"].astype("string").str.startswith("failed").sum()
    partial = df["status"].astype("string").str.startswith("partial").sum()
