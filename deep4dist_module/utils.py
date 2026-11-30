#import matplotlib.pyplot as plt
#import seaborn as sns
import numpy as np
import io
from PIL import Image

import torch
import torch.nn as nn

import yaml
from omegaconf import DictConfig, ListConfig
from rich import get_console
from rich.style import Style
from rich.tree import Tree
from pytorch_lightning.utilities import rank_zero_only
from pathlib import Path
from typing import Mapping

# #### Confusion Matrix plotting
# def plot_confusion_matrix(cm, class_names):
    # fig, ax = plt.subplots(figsize=(10, 8))
    # sns.heatmap(cm.cpu().numpy(), annot=True, fmt="d", cmap="Blues",
                # xticklabels=class_names, yticklabels=class_names)
    # ax.set_xlabel("Predicted Labels")
    # ax.set_ylabel("True Labels")
    # ax.set_title("Confusion Matrix")
    # fig.tight_layout()

    # # Convert to numpy image
    # buf = io.BytesIO()
    # plt.savefig(buf, format='png')
    # buf.seek(0)
    # image = Image.open(buf)
    # image = np.array(image)
    # plt.close(fig)
    # return image

def load_checkpoint(ckpt_path, model, weights_only):
    checkpoint = torch.load(ckpt_path, weights_only=weights_only, map_location=lambda storage, loc: storage)
    state_dict=checkpoint['state_dict']
    
    cleaned_state_dict = {k[len("model."):] if k.startswith("model.") else k: v
                      for k, v in state_dict.items()}
    if model is not None:
        model.load_state_dict(cleaned_state_dict, strict=False)
    return model
    


def load_pretrained_weights(
    model: nn.Module,
    checkpoint: str | Path,
) -> Mapping:

    checkpoint = str(checkpoint) if checkpoint is not None else None

    if checkpoint is None or not Path(checkpoint).is_file():
        print(
            'Error with checkpoint provided: either a .ckpt with a "state_dict" '
            'key or an OrderedDict pt/pth file'
        )
        return {}
    weights = torch.load(checkpoint, map_location="cpu")
    w_keys = weights.keys()
    if 'state_dict' in list(w_keys):
        weights = weights["state_dict"]

    first_key = list(weights.keys())[0]
    if first_key.startswith("model.seg_model."):
        stripped = {}
        for k, v in weights.items():
            _, _, new_k = k.partition("model.seg_model.")
            if new_k: 
                stripped[new_k] = v
        weights = stripped
    elif first_key.startswith("model."):
        stripped = {}
        for k, v in weights.items():
            _, _, new_k = k.partition("model.")
            if new_k: 
                stripped[new_k] = v
        weights = stripped

    model_sd = model.state_dict()
    filtered = {}
    for k, v in weights.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)

    if missing:
        print(f"[load_pretrained_weights] Missing keys (not loaded): {len(missing)}--> {missing}")
    if unexpected:
        print(f"[load_pretrained_weights] Unexpected keys (ignored): {len(unexpected)}--> {unexpected}")

    return model

##########----- Utils Yaml -----#########
def read_config(file_path):
    with open(file_path, "r") as f:
        return yaml.safe_load(f)
@rank_zero_only
def print_config(config: DictConfig) -> None:
    """Print content of given config using Rich library and its tree structure.
    Args: config: Config to print to console using a Rich tree.
    """
    def walk_config(tree: Tree, config: DictConfig):
        """Recursive function to accumulate branch."""
        for group_name, group_option in config.items():
            if isinstance(group_option, dict):
                #print('HERE', group_name)
                branch = tree.add(str(group_name), style=Style(color='yellow', bold=True))
                walk_config(branch, group_option)
            elif isinstance(group_option, ListConfig):
                if not group_option:
                    tree.add(f'{group_name}: []', style=Style(color='yellow', bold=True))
                else:
                    tree.add(f'{str(group_name)}: {group_option}', style=Style(color='yellow', bold=True))
            else:
                if group_name == '_target_':
                    tree.add(f'{str(group_name)}: {group_option}', style=Style(color='white', italic=True, bold=True))
                else:
                    tree.add(f'{str(group_name)}: {group_option}', style=Style(color='yellow', bold=True))
    tree = Tree(
        ':deciduous_tree: Configuration Tree ',
        style=Style(color='white', bold=True, encircle=True),
        guide_style=Style(color='bright_green', bold=True),
        expanded=True,
        highlight=True,
    )
    walk_config(tree, config)
    get_console().print(tree)
 