# Deep4Dist-MM

Implementation accompanying the paper “Multimodal Fusion of VHR Imagery and Sentinel Time Series for High-Resolution Forest Disturbance Segmentation”.

The framework combines VHR aerial imagery with Sentinel-1, Sentinel-2, and NBR time series to segment background, bark-beetle mortality, clear-cut, and windthrow.

## Repository structure

- `deep4dist_module/` — models, data loaders, and training code.
- `config/` — experiment configurations.
- `data/metadata/` — spatial training, validation, and test assignments.
- `data_preprocessing/` — data preparation scripts.
- `evaluation/` — prediction and analysis scripts for the paper experiments.

## Setup

## Installation

```bash
conda create -n deep4dist -c conda-forge python=3.10.11
conda activate deep4dist
git clone https://github.com/enmanuelrodpau/deep4dist-mm.git
cd deep4dist-mm
pip install -r requirements.txt
```

Input imagery, reference masks, and pretrained weights must be supplied separately.

## Training

From the repository root:

    cd deep4dist_module
    python train_fusionNet.py ../config late_fusion_lcsw.yml

Replace the configuration filename with one of:

| Model | Configuration |
| --- | --- |
| VHR U-Net | `vhr_only_unet.yml` |
| VHR DeepLabV3+ | `vhr_only_deeplab3plus.yml` |
| VHR U-Net++ | `vhr_only_unetplusplus.yml` |
| Satellite-only | `sat_only.yml` |
| Feature fusion, concatenation | `feature_fusion_concat.yml` |
| Feature fusion, LCSW | `feature_fusion_lcsw.yml` |
| Late fusion, concatenation | `late_fusion_concat.yml` |
| Late fusion, LCSW | `late_fusion_lcsw.yml` |

The trainer iterates over five spatial splits, each using three folds for training, one for validation, and one for testing. Set `run_ablation: false` for the main experiments or `true` for satellite-input and temporal-window ablations.

## Evaluation

The `evaluation/` directory contains scripts for prediction generation, pixel-purity and morphology analyses, confusion matrices, temporal attention, and qualitative comparisons. Update their paths and model selections before execution.
