import pandas as pd
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import rasterio
import torch.nn.functional as F

def read_msk(raster_file, num_classes) -> torch.Tensor:
    if Path(raster_file).exists():
        with rasterio.open(raster_file) as src_msk:
            array = src_msk.read(1)
            array = F.one_hot(torch.as_tensor(array, dtype=torch.long), num_classes=num_classes).permute(2, 0, 1)
        return array
    return None


def area_and_boundary_from_mask(mask_onehot):
    """
    mask_onehot: (N, H, W) tensor, binary {0,1} or bool

    Returns:
        area_pixels:     (N,) tensor
        boundary_pixels: (N,) tensor

    Outer image border is NOT counted as boundary by itself.
    """
    x = mask_onehot.bool()

    area_pixels = x.sum(dim=(1, 2))

    boundary = torch.zeros_like(x, dtype=torch.bool)

    # vertical differences
    diff_v = x[:, 1:, :] != x[:, :-1, :]
    boundary[:, 1:, :] |= diff_v
    boundary[:, :-1, :] |= diff_v

    # horizontal differences
    diff_h = x[:, :, 1:] != x[:, :, :-1]
    boundary[:, :, 1:] |= diff_h
    boundary[:, :, :-1] |= diff_h

    # keep only boundary pixels that belong to the class
    boundary = boundary & x

    boundary_pixels = boundary.sum(dim=(1, 2))

    return area_pixels.cpu().numpy(), boundary_pixels.cpu().numpy()


def _binned_stats(x, y, edges):
    """
    x: values to bin (NumPy array)
    y: metric values (IoU)
    edges: bin edges
    returns mean, std, count
    """
    x = np.asarray(x)
    y = np.asarray(y)
    edges = np.asarray(edges)

    n_bins = len(edges) - 1
    bin_idx = np.searchsorted(edges, x, side="left") - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    count = np.bincount(bin_idx, minlength=n_bins)
    sum_y = np.bincount(bin_idx, weights=y, minlength=n_bins)
    sum_sq_y = np.bincount(bin_idx, weights=y**2, minlength=n_bins)

    mean = np.full(n_bins, np.nan)
    std = np.full(n_bins, np.nan)

    valid = count > 0

    mean[valid] = sum_y[valid] / count[valid]
    var = sum_sq_y[valid] / count[valid] - mean[valid]**2
    std[valid] = np.sqrt(np.maximum(var, 0))

    return mean, std, count


def compute_landcover_diagnostics(
    purity_df,
    iou_df,
    patch_h,
    patch_w,
    pixel_size_m,
    boundary_df=None,
    area_df=None,
    ignore_zero_purity=True,
    ignore_zero_iou=True,
    classes = None,
    sample_id_column = "tile_name",
):
    """
    Compute sample-level land-cover diagnostics without binning.

    Inputs:
        purity_df:   DataFrame with columns ['BG', 'BB', 'CC', 'WT']
        iou_df:      DataFrame with the same columns
        boundary_df: Optional DataFrame with the same columns
        area_df:     Optional DataFrame with the same columns

    Returns:
        DataFrame with columns:
            sample_id
            class
            purity
            iou
            area_ha
            fragmentation

    Fragmentation = boundary_pixels / area_pixels
    """

    patch_pixels = patch_h * patch_w
    pixel_area_ha = pixel_size_m**2 / 10000.0

    #classes = [c for c in purity_df.columns if c in iou_df.columns]

    results = []

    for cls in classes:

        purity = np.clip(
            purity_df[cls].to_numpy(dtype=float), 0, 1
        )
        iou = iou_df[cls].to_numpy(dtype=float)

        mask = np.isfinite(purity) & np.isfinite(iou)

        if ignore_zero_purity:
            mask &= purity > 0
        if ignore_zero_iou:
            mask &= iou > 0

        if area_df is not None and cls in area_df.columns:
            area_px = area_df[cls].to_numpy(dtype=float)
        else:
            area_px = purity * patch_pixels

        mask &= np.isfinite(area_px) & (area_px > 0)

        area_ha = area_px * pixel_area_ha

        fragmentation = np.full(len(purity), np.nan)

        if boundary_df is not None and cls in boundary_df.columns:
            boundary_px = boundary_df[cls].to_numpy(dtype=float)

            np.divide(
                boundary_px,
                area_px,
                out=fragmentation,
                where=np.isfinite(area_px) & (area_px > 0),
            )

            fragmentation[
                ~np.isfinite(fragmentation) | (fragmentation < 0)
            ] = np.nan

        df_cls = pd.DataFrame({
            "sample_id": purity_df[sample_id_column].tolist(),
            "class": cls,
            "purity": purity,
            "iou": iou,
            "area_ha": area_ha,
            "fragmentation": fragmentation,
        })

        results.append(df_cls.loc[mask])

    if not results:
        return pd.DataFrame(columns=[
            sample_id_column, "class", "purity", "iou",
            "area_ha", "fragmentation"
        ])

    return pd.concat(results, ignore_index=True)

metadata = pd.read_csv('/data/metadata/fold_1.csv')
tile_names = metadata.tile_name.tolist()
num_classes = 4
out_dir = Path('/results/area_boundary')

out_dir.mkdir(exist_ok=True, parents=True)

class_names = {
    0: "BG",
    1: "BB",
    2: "CC",
    3: "WT",
}

vhr_msk_dir_path = Path("/data/vhr_dataset/mask")

areas, boundaries = [],[]
for tile in tqdm(tile_names):
    msk = read_msk(f"{vhr_msk_dir_path}/{tile}.tif", num_classes)
    area,boundary = area_and_boundary_from_mask(msk)
    areas.append(area)
    boundaries.append(boundary)
    
area_df = pd.DataFrame(np.stack(areas, axis=0),
                      index = list(range(0, len(areas))),
                      columns = list(class_names.values()))
boundary_df = pd.DataFrame(np.stack(boundaries, axis=0),
                      index = list(range(0, len(boundaries))),
                      columns = list(class_names.values()))
area_df["tile_name"] = tile_names
boundary_df["tile_name"] = tile_names

area_df.to_csv(out_dir/"class_pixels_within_per_tile.csv", index=False)
boundary_df.to_csv(out_dir/"class_pixels_boundary_per_tile.csv", index=False)

# Reorder DataFrames according to tile_names
model_list = ["late_lcsw", "vhr_unet"]

for model_name in model_list:
    purity_df = pd.read_csv(out_dir.parent / f"tile_purity_samples_{model_name}.csv")
    iou_df = pd.read_csv(out_dir.parent /f"tile_iou_samples_{model_name}.csv")
    
    area_df = (
        area_df.set_index("tile_name")
        .reindex(tile_names)
        .rename_axis("tile_name")
        .reset_index()
    )
    
    
    boundary_df = (
        boundary_df.set_index("tile_name")
        .reindex(tile_names)
        .rename_axis("tile_name")
        .reset_index()
    )
    
    
    purity_df = (
        purity_df.set_index("tile_name")
        .reindex(tile_names)
        .rename_axis("tile_name")
        .reset_index()
    )
    
    iou_df = (
        iou_df.set_index("tile_name")
        .reindex(tile_names)
        .rename_axis("tile_name")
        .reset_index()
    )
    
    diagnostics_df = compute_landcover_diagnostics(
        area_df = area_df,
        purity_df=purity_df,
        iou_df=iou_df,
        boundary_df=boundary_df,
        patch_h=500,
        patch_w=500,
        pixel_size_m=0.2,
        ignore_zero_purity=True,
        ignore_zero_iou=False,
        classes = list(class_names.values())
    )
    
    diagnostics_df.to_csv(out_dir/f'sample_iou_purity_area_complexity_{model_name}.csv')