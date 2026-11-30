from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb

import rasterio
import numpy as np
import pandas as pd
from pathlib import Path

def read_msk( raster_file):
    """
    Read a single-band mask raster and return one-hot tensor (K,H,W).
    Returns None if mask path is missing.
    """
    if vhr_msk_dir_path and Path(raster_file).exists():
        with rasterio.open(raster_file) as src_msk:
            array = src_msk.read(1)
            
        return array
    return None

def read_img(raster_file, channels):
    with rasterio.open(raster_file) as src_img:
        array = src_img.read(channels)
        
    return array

#### User input
vhr_msk_dir_path = Path("/data/vhr_dataset")
out_pth = Path('/results/vhr_multimodal_diff_comp')
pred_path = Path('/results/predictions/test_folds')

tiles = ["dop20rgbi_32_340_5554_2_rp_2023_014_003", 
         "dop20rgbi_32_436_5608_2_rp_2023_017_006",
         "dop20rgbi_32_432_5606_2_rp_2023_002_017",
         "dop20rgbi_32_436_5610_2_rp_2023_002_012", 
         
        ]

vhr_pred_dir_path= pred_path/"vhr_unet"
fused_pred_dir_path = pred_path/'late_lcsw'

colors = [
    "black",    # BG
    "#fdae61",  # BB
    "#d73027",  # CC
    "#74add1"   # WT
]
cmap = ListedColormap(colors)

source_colors =  ["#8A9197", "#D5E4A2", "#46732E"]
source_cmap = ListedColormap(source_colors)

out_pth.mkdir(parents=True, exist_ok=True)
#source_colors =  ["#F2E3C4", "#3C5488B2", "#8491B4B2"]
#source_cmap = ListedColormap(source_colors)


fig, axes = plt.subplots(len(tiles), 5, figsize=(11, 9))

for row, tile in enumerate(tiles):
    img = read_img(f'{vhr_msk_dir_path}/image/{tile}.tif', [1, 2, 3])
    msk = read_msk(f'{vhr_msk_dir_path}/mask/{tile}.tif').swapaxes(0, -1)
    pred_vhr = read_msk(f'{vhr_pred_dir_path}/{tile}.tif').swapaxes(0, -1)
    pred_fused = read_msk(f'{fused_pred_dir_path}/{tile}.tif').swapaxes(0, -1)

    img = img.swapaxes(0, -1)

    diff_from_vhr = np.where(pred_vhr > 0, 1, 0)
    diff_from_fused = np.where(pred_fused > 0, 2, 0)
    diff_mask = diff_from_vhr + diff_from_fused
    diff_mask = np.where(diff_mask == 3, 0, diff_mask)

    plot_data = [
        (img, None, None, None, "RGB"),
        (msk, cmap, 0, 3, "Label"),
        (pred_vhr, cmap, 0, 3, "VHR only"),
        (pred_fused, cmap, 0, 3, "Multimodal"),
        (diff_mask, source_cmap, 0, 2, "Pred difference"),
    ]

    for col, (data, plot_cmap, vmin, vmax, title) in enumerate(plot_data):
        if plot_cmap is None:
            axes[row, col].imshow(data)
        else:
            axes[row, col].imshow(
                    data,
                    cmap=plot_cmap,
                    vmin=vmin,
                    vmax=vmax,
                    interpolation="nearest",
                    alpha=1.0
                )

        axes[row, col].set_title(title if row == 0 else "")
        axes[row, col].axis("off")

class_legend = [
    Patch(facecolor="black", label="BG"),
    Patch(facecolor="#fdae61", label="BB"),
    Patch(facecolor="#d73027", label="CC"),
    Patch(facecolor="#74add1", label="WT"),
]

source_legend = [
    Patch(facecolor=source_colors[0], label="Same"),
    Patch(facecolor=source_colors[1], label="VHR only"),
    Patch(facecolor=source_colors[2], label="Multimodal"),
]

fig.legend(
    handles=class_legend + source_legend,
    title="",
    loc="lower center",
    ncol=7,
    bbox_to_anchor=(0.5, -0.02),
    frameon=False
    
)

fig.subplots_adjust(
    left=0.01,
    right=0.99,
    top=0.97,
    bottom=0.03,
    wspace=0.01,
    hspace=0.05
)
plt.tight_layout()

plt.savefig(out_pth/"comparison_tiles_vhr_multimodal.pdf", dpi=600, bbox_inches="tight")

