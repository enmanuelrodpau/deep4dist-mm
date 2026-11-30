"""
Multimodal + multitemporal segmentation models.

This file defines:
1) A VHR (very-high-resolution) UNet-like segmentation model built with segmentation_models_pytorch.
2) A satellite (SAT) model wrapper around a pre-trained "Galileo" encoder (loaded from a folder),
   producing per-pixel logits via a lightweight 1x1 Conv classifier.
3) An end-to-end fusion model that combines VHR + SAT predictions using either:
   - last-layer fusion (deep supervision / multi-loss), or
   - modulated fusion.

Notes for contributors
----------------------
- `SingleFileEncoder` (from `single_file_galileo`) is expected to load a pre-trained encoder checkpoint
  from `config['sat_weights_path']`.
- Fine-tuning can be disabled ("frozen"), full, or LoRA-based (low-rank adapters injected into attention).
- Input packing for Galileo encoder is positional: `x` is a list/tuple of 9 tensors (x[0]..x[8]).
  Keep this consistent with `SingleFileEncoder`'s forward signature.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import copy

from single_file_galileo import Encoder as SingleFileEncoder

from attention_module import TemporalAttention

from fusion_module import (
    LateFusionModule,
    LinearSum_,
    UniformSum_,
    Product_,
    Stacking_,
    Concatenate_,
    FeatureFusionModule,
)

import segmentation_models_pytorch as smp
from utils import load_pretrained_weights

# ----------------------------------------------------
# LoRA adapter for Galileo ft_type = 'lora'
# ----------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, original_linear, r=8, alpha=1.0):
        super().__init__()
        self.original = original_linear
        self.r = r
        self.alpha = alpha
        self.scaling = self.alpha / self.r

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)

        # Freeze original weights
        for param in self.original.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.original(x) + self.scaling * self.lora_B(self.lora_A(x))


# ----------------------------------------------------
# VHR model definition (e.g., Unet / FPN / etc. from SMP)
# ----------------------------------------------------
def CreateVhrModel(config):
    """
    Build a VHR segmentation model using segmentation_models_pytorch.

    Expected config keys
    --------------------
    - architecture: str, SMP architecture name (e.g., 'Unet', 'FPN', ...)
    - encoder: str, SMP encoder backbone name (e.g., 'resnet34', ...)
    - num_classes: int, number of segmentation classes
    - vhr_channels: list, channels used as VHR input (len(...) -> in_channels)
    - vhr_encoder_init: encoder weights spec for SMP (e.g., 'imagenet', None, ...)
    - vhr_weights_path: optional path to a checkpoint to load (can be None)
    """
    vhr_model = smp.create_model(
        arch=config["architecture"],
        encoder_name=config["encoder"],
        classes=config["num_classes"],
        in_channels=len(config["vhr_channels"]),
        encoder_weights=config["vhr_encoder_init"],
    )

    # Optionally load your own VHR pretrained weights
    if config["vhr_weights_path"] is not None:
        vhr_model = load_pretrained_weights(vhr_model, config["vhr_weights_path"])
        
    if config["encoder"].startswith("efficientnet"):
        for name in ("_conv_head", "_bn1"):
            module = getattr(vhr_model.encoder, name, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = False

    return vhr_model

# ----------------------------------------------------
# Galileo Sat model definition 
# ----------------------------------------------------

class GalileoLinear(nn.Module):
    """
    Wraps a pre-trained Galileo encoder and produces segmentation logits via a 1x1 conv.

    High-level flow
    ---------------
    - Load Galileo encoder from disk.
    - Configure fine-tuning strategy:
        * 'lora': freeze encoder and inject LoRA adapters into q/v projection layers.
        * 'full': train all encoder parameters.
        * otherwise: freeze encoder parameters (inference-style feature extraction).
    - Detect available modalities from paths in config (sen1/sen2/senX/era5/srtm).
    - Build a feature fusion layer across modalities (sum/mean/product/conv/concat).
    - Forward:
        * Run encoder -> get {space_time_x, space_x, time_x, static_x}
        * Reduce temporal dims to per-pixel features for each modality
        * Fuse modality features -> classify to `sat_classes` with 1x1 conv
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.sen_return = None
        self.attn = None

        # Load Galileo encoder weights on CPU; caller can move module to GPU after init.
        # NOTE: `.float()` ensures fp32 weights; change if you want mixed precision.
        self.encoder = SingleFileEncoder.load_from_folder(
            Path(self.config["sat_weights_path"]),
            device=torch.device("cpu"),
        ).float()  # <--- explicitly loaded on CPU
        
        
         # --------------------------
        # Determine which modalities are available
        # --------------------------
        # Convention:
        # - "senX" means both Sentinel-1 and Sentinel-2 are provided together
        # - otherwise use "sen1" or "sen2" alone
        # - optional static (srtm) and temporal (era5)
        self.avail_modalities = {
            "latlon" : 1 if self.config["use_latlon"] else 0,
            "senX": 1
            if (
                self.config["sen1_dir_path"] is not None
                and self.config["sen2_dir_path"] is not None
            )
            else 0,
            "sen1": 1
            if self.config["sen1_dir_path"] is not None
            and self.config["sen2_dir_path"] is None
            else 0,
            "sen2": 1
            if self.config["sen2_dir_path"] is not None
            and self.config["sen1_dir_path"] is None
            else 0,
            "era5": 1 if self.config["era5_dir_path"] is not None else 0,
            "srtm": 1 if self.config["srtm_dir_path"] is not None else 0,
        }

        # Keep only enabled modalities
        self.avail_modalities = {k: v for k, v in self.avail_modalities.items() if v > 0}
        self.input_modalities = sum(self.avail_modalities.values())

        # If VI (vegetation indices or similar) is computed by the encoder, it affects channel layout
        self.vi_ = self.config["add_vi"]

        # --------------------------
        # Fine-tuning strategy
        # --------------------------
        if self.config["ft_type"] == "lora":
            # Freeze backbone, then inject LoRA adapters into attention projections.
            for p in self.encoder.parameters():
                p.requires_grad = False

            # Assumes each encoder block has `.attn.q` and `.attn.v`.
            # LoRALinear is expected to come from `ltae`.
            for block in self.encoder.blocks:
                block.attn.q = LoRALinear(
                    block.attn.q, r=self.config["rank"], alpha=self.config["alpha"]
                )
                block.attn.v = LoRALinear(
                    block.attn.v, r=self.config["rank"], alpha=self.config["alpha"]
                )

        elif self.config["ft_type"] == "full":
            # Full fine-tuning of Galileo encoder
            for p in self.encoder.parameters():
                p.requires_grad = True
            #self.encoder.pos_embed.requires_grad = False 

        else:
            # Default: frozen feature extractor
            for p in self.encoder.parameters():
                p.requires_grad = False
                
        self.encoder.pos_embed.requires_grad_(False)
        self.encoder.month_embed.requires_grad_(False)
        
        avail = {m.lower() for m in self.avail_modalities}

        freeze_prefixes = []
        
        if "senx" not in avail and "sen1" not in avail:
            freeze_prefixes.extend(["space_time_embed.S1", "encoder.space_time_embed.S1"])
            
        if "senx" not in avail and "sen2" not in avail:
            freeze_prefixes.extend(["space_time_embed.S2", "encoder.space_time_embed.S2"])
            
        if self.vi_ is None:
            freeze_prefixes.extend(["space_time_embed.NDVI", "encoder.space_time_embed.NDVI"])

        if "srtm" not in avail:
            freeze_prefixes.extend(["space_embed.SRTM", "encoder.space_embed.SRTM"])

        if "era5" not in avail:
            freeze_prefixes.extend(["time_embed.ERA5", "encoder.time_embed.ERA5"])

        if "latlon" not in avail:
            # adjust this depending on what latlon is supposed to control
            freeze_prefixes.extend(["static_embed.location", "encoder.static_embed.location"])

        #Freeze all other modality embeddings that are not use in this work
        freeze_prefixes.extend([
            "static_embed.LS",
            "static_embed.DW_static",
            "static_embed.WC_static",
            "encoder.static_embed.LS",
            "encoder.static_embed.DW_static",
            "encoder.static_embed.WC_static",
        ])        
        freeze_prefixes.extend(["space_embed.DW","encoder.space_embed.DW"])
        freeze_prefixes.extend(["space_embed.WC", "encoder.space_embed.WC"])
        freeze_prefixes.extend(["time_embed.TC","encoder.time_embed.TC"])
        freeze_prefixes.extend(["time_embed.VIIRS","encoder.time_embed.VIIRS"])

        freeze_prefixes = tuple(freeze_prefixes)

        for name, param in self.encoder.named_parameters():
            if name.startswith(freeze_prefixes):
                param.requires_grad_(False)

        # LayerNorm per modality, applied over the feature dimension
        # Expected feature dim: config['in_dim']
        self.bn_layers = nn.ModuleDict(
            {m: nn.LayerNorm(self.config["in_dim"]) for m in self.avail_modalities}
        )

        self.fusion_method = self.config["galileo_fusion"]

        # --------------------------
        # Fusion block across modalities
        # --------------------------
        # Behavior:
        # - If only one satellite modality (sen1/sen2/senX), just concatenate (no-op for a single tensor)
        # - If multiple modalities including era5/srtm, optionally apply sum/mean/product/conv fusion
        # - Otherwise fall back to concatenation
        if (
            self.input_modalities == 1
            and (
                "sen1" in self.avail_modalities
                or "sen2" in self.avail_modalities
                or "senX" in self.avail_modalities
            )
        ):
            self.fusion_layer_ = nn.Sequential(Concatenate_())

        elif (
            self.input_modalities > 1
            and self.fusion_method == "sum"
            and ("era5" in self.avail_modalities or "srtm" in self.avail_modalities or "latlon" in self.avail_modalities)
        ):
            self.fusion_layer_ = nn.Sequential(Stacking_(), LinearSum_())

        elif (
            self.input_modalities > 1
            and self.fusion_method == "mean"
            and ("era5" in self.avail_modalities or "srtm" in self.avail_modalities or "latlon" in self.avail_modalities)
        ):
            self.fusion_layer_ = nn.Sequential(Stacking_(), UniformSum_())

        elif (
            self.input_modalities > 1
            and self.fusion_method == "product"
            and ("era5" in self.avail_modalities or "srtm" in self.avail_modalities or "latlon" in self.avail_modalities)
        ):
            self.fusion_layer_ = nn.Sequential(Stacking_(), Product_())

        elif (
            self.input_modalities > 1
            and self.fusion_method == "concat"
            and ("era5" in self.avail_modalities or "srtm" in self.avail_modalities or "latlon" in self.avail_modalities)
        ):
            # For conv fusion, concatenate feature maps along channel dim, then 1x1 project back
            in_channels = self.input_modalities * self.config["head_input_dim"]

            self.fusion_layer_ = nn.Sequential(
                Concatenate_(),
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=self.config["head_input_dim"],
                    kernel_size=1,
                    padding=0,
                    bias=True,
                ),
            )
        else:
            # Default: concatenate modality feature maps along channel dim
            self.fusion_layer_ = nn.Sequential(Concatenate_())
            
        if self.config["decoder_type"] == "linearattn":
            self.use_temporal_attention= True
            self.sen_temporal_attention = TemporalAttention(d_in=self.config['in_dim'])
            if "era5" in self.avail_modalities:
                self.era5_temporal_attention = TemporalAttention(d_in=self.config['in_dim'])
            
            self.return_temporal_attn = self.config["return_attn"]
        else:
            self.sen_temporal_attention =nn.Identity()
            self.era5_temporal_attention =nn.Identity()

        # Final per-pixel classifier for satellite branch
        self.LinearClassifier = nn.Conv2d(
            self.config["head_input_dim"], self.config["sat_classes"], kernel_size=1
        )

    def forward(self, x, dates):
        """
        Forward pass through Galileo + fusion + classifier.

        Parameters
        ----------
        x : sequence of tensors
            Expected length 9: x[0]..x[8]. These are passed verbatim to the encoder.
            Their meaning depends on `SingleFileEncoder` implementation (modalities, masks, metadata, ...).
        dates : any
            Currently unused here; kept for API compatibility / future temporal encoding for LTAE.

        Returns
        -------
        out : torch.Tensor
            Satellite logits of shape [B, sat_classes, H_p, W_p] (patch grid resolution).
        """
        
        # Run Galileo encoder; patch_size controls spatial tokenization / grid size
        out_encoder = self.encoder(
            x[0],
            x[1],
            x[2],
            x[3],
            x[4],
            x[5],
            x[6],
            x[7],
            x[8],
            patch_size=int(self.config["patch_size"]),
        )

        # Convention: first 4 outputs correspond to different token types
        space_time_x, space_x, time_x, static_x = out_encoder[:4]
        
        # space_time_x expected shape:
        # [B, H_p, W_p, T, ?, D] where:
        # - H_p, W_p: patch grid resolution
        # - T: temporal length
        # - D: feature dimension
        B, H_p, W_p, T, _, D = space_time_x.shape

        # Feature map container (each entry will become [B, C, H_p, W_p])
        feat_dict = {"senX": None, "sen1": None, "sen2": None, "srtm": None, "era5": None, "latlon": None}
        
        # --------------------------
        # LatLon features (static tokens)
        # --------------------------
        if "latlon" in self.avail_modalities:
            static_feat = static_x[:,1,:].squeeze(1)
            static_feat = static_feat.unsqueeze(1).unsqueeze(1)
            static_feat = static_feat.expand(-1, H_p, W_p, -1) 

            static_feat = self.bn_layers["latlon"](static_feat)
            feat_dict["latlon"] = static_feat.permute(0, 3, 1, 2)

        # --------------------------
        # Sentinel features (spatio-temporal)
        # --------------------------
        
        s_t_m=out_encoder[4]
        t_mask = (s_t_m[:, 0, 0, :, 0] > 0.5).bool()
        
        if "senX" in self.avail_modalities:
            # space_time_x includes multiple streams; some setups append VI channels.
            # If VI is not used, drop the last stream before pooling.
            if self.vi_ is None:
                # remove VI stream then average over time + stream dims
                sen_x = space_time_x[..., :-1, :].mean(dim=4)
                self.sen_return = sen_x
                if self.use_temporal_attention:
                    sen_x,self.attn = self.sen_temporal_attention(sen_x, t_mask=t_mask, return_weights=self.return_temporal_attn)
                else:
                    sen_x = sen_x.mean(dim=3)
            else:
                # keep all streams and average over time + stream dims
                sen_x = space_time_x[..., :].mean(dim=4)
                self.sen_return = sen_x
                if self.use_temporal_attention:
                    sen_x, self.attn = self.sen_temporal_attention(sen_x, t_mask=t_mask, return_weights= self.return_temporal_attn)
                else:
                    sen_x = sen_x.mean(dim=3)

            # Normalize per-location feature vector
            sen_x = self.bn_layers["senX"](sen_x)

            # Convert to [B, C, H_p, W_p]
            feat_dict["senX"] = sen_x.permute(0, 3, 1, 2) if sen_x is not None else None

        elif "sen1" in self.avail_modalities and "senX" not in self.avail_modalities:
            # Sentinel-1 uses stream index 0 in the "?" dimension
            sen1_x = space_time_x[..., 0, :]
            self.sen_return = sen1_x
            if self.use_temporal_attention:
                sen1_x, self.attn = self.sen_temporal_attention(sen1_x, t_mask=t_mask, return_weights= self.return_temporal_attn)
            else:
                sen1_x = sen1_x.mean(dim=3)
            
            sen1_x = self.bn_layers["sen1"](sen1_x)
            feat_dict["sen1"] = sen1_x.permute(0, 3, 1, 2) if sen1_x is not None else None

        elif "sen2" in self.avail_modalities and "senX" not in self.avail_modalities:
            # Sentinel-2 uses stream index 1 (and possibly VI at the end).
            if self.vi_ is None:
                # drop VI stream if not used
                sen2_x = space_time_x[..., 1:-1, :].mean(dim=4)
                self.sen_return = sen2_x
                if self.use_temporal_attention:
                    sen2_x, self.attn = self.sen_temporal_attention(sen2_x, t_mask=t_mask, return_weights= self.return_temporal_attn)
                else:
                    sen2_x = sen2_x.mean(dim=3)
            else:
                sen2_x = space_time_x[..., 1:, :].mean(dim=4)
                self.sen_return = sen2_x
                
                if self.use_temporal_attention:
                    sen2_x,self.attn = self.sen_temporal_attention(sen2_x, t_mask=t_mask, return_weights=self.return_temporal_attn)
                else:
                    sen2_x = sen2_x.mean(dim=3)
                

            sen2_x = self.bn_layers["sen2"](sen2_x)
            feat_dict["sen2"] = sen2_x.permute(0, 3, 1, 2) if sen2_x is not None else None

        else:
            raise ValueError("You must provide Sentinel-1 or Sentinel-2 inputs")

        # --------------------------
        # ERA5 features (time tokens)
        # --------------------------
        if "era5" in self.avail_modalities:
            # time_x expected shape includes a temporal token dimension and feature dim
            # This collapses time tokens to a single vector and broadcasts spatially.
            time_feat = time_x[..., 0, :]
            time_feat = time_feat.unsqueeze(1).unsqueeze(1)
            time_feat = time_feat.expand(-1, H_p, W_p, -1, -1)
            if self.use_temporal_attention:
                time_feat, _ = self.era5_temporal_attention(time_feat, t_mask=t_mask, return_weights=False)
            else:
                time_feat = time_feat.mean(dim=-2)
            

            time_feat = self.bn_layers["era5"](time_feat)
            feat_dict["era5"] = time_feat.permute(0, 3, 1, 2)
            

        # --------------------------
        # SRTM features (space tokens)
        # --------------------------
        if "srtm" in self.avail_modalities:
            # space_x expected to contain spatial tokens; index 0 selects srtm stream/token
            space_feat = space_x[..., 0, :]
            space_feat = self.bn_layers["srtm"](space_feat)
            feat_dict["srtm"] = space_feat.permute(0, 3, 1, 2)

        # --------------------------
        # Fuse modalities and classify
        # --------------------------
        # Keep ordering consistent with avail_modalities.keys()
        out = self.fusion_layer_([feat_dict[key] for key in self.avail_modalities.keys()])
        logits_up = F.interpolate(out, size=(out.shape[-2] * self.config['patch_size'], out.shape[-1] * self.config['patch_size']), mode="bilinear", align_corners=False)
        seg_out = self.LinearClassifier(logits_up)
        

        return seg_out, logits_up, self.attn








# ----------------------------------------------------
# End-to-end VHR + SAT fusion model (deep supervision)
# ----------------------------------------------------
class LateFusionModel(nn.Module):
    """
    Joint model:
    - VHR branch: SMP segmentation model operating at high spatial resolution.
    - SAT branch: GalileoLinear producing coarse patch-grid logits.
    - Fusion block combines both branches and returns:
        fused_logits, vhr_logits, sat_logits

    Fusion strategies
    -----------------
    - 'last_layer_fusion':
        Replace both heads with Identity to extract feature maps, then fuse features.
    - 'modulated':
        Fuse logits/features using a modulation-based module.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Create VHR model (SMP)
        self.vhr_model = CreateVhrModel(self.config)

        # Create satellite model (Galileo + linear head)
        self.sat_model = GalileoLinear(self.config)
        
        # Replace heads so we can fuse intermediate feature maps instead of logits
        self.vhr_model.segmentation_head = nn.Identity()

        # vhr_channels is hard-coded to 16 here; ensure it matches the VHR backbone output channels.
        self.fusion_block = LateFusionModule(
            vhr_channels=16,
            sat_channels=self.config["in_dim"],
            num_classes=self.config["num_classes"],
            fusion_method=self.config["fusion_method"],
            use_gca=self.config["use_gated_attn"],
            w_init=self.config["sensor_weight"],
            after_relu=False, 
            spatial = False

        )
        
 

    def forward(self, vhr_input, galileo_input, dates):
        """
        Parameters
        ----------
        vhr_input : torch.Tensor
            Input image tensor for the VHR branch (shape depends on SMP model).
        galileo_input : sequence of tensors
            The 9-element input pack for GalileoLinear.
        dates : any
            Forwarded to satellite model; currently unused inside GalileoLinear.

        Returns
        -------
        fused_logits, vhr_logits, sat_logits : torch.Tensor
            - vhr_logits at (cropped) VHR resolution
            - sat_logits upsampled to match VHR spatial resolution
            - fused_logits produced by fusion_block
        """
        # VHR forward (crop to 500x500; assumes output is larger)
        vhr_logits = self.vhr_model(vhr_input)[..., :500, :500]

        # SAT forward (coarser patch grid)
        sat_seg_logits, sat_emb,_ = self.sat_model(galileo_input, dates)
        
        # Upsample SAT logits to VHR resolution for fusion / comparison
        H, W = vhr_logits.shape[-2:]        
        sat_emb = F.interpolate(sat_emb, size=(H, W), mode="bilinear", align_corners=False)

        # Fusion block returns fused + optionally branch outputs (used for deep supervision)
        fused_logits, vhr_logits = self.fusion_block(vhr_logits, sat_emb)

        

        return fused_logits, vhr_logits, sat_seg_logits
        
####################################################
class FeatureFusionModel(nn.Module):
    """
    Joint model:
    - VHR branch: SMP segmentation model operating at high spatial resolution.
    - SAT branch: GalileoLinear producing coarse patch-grid logits.
    - Fusion block combines both branches and returns:
        fused_logits, vhr_logits, sat_logits

    Fusion strategies
    -----------------
    - 'last_layer_fusion':
        Replace both heads with Identity to extract feature maps, then fuse features.
    - 'modulated':
        Fuse logits/features using a modulation-based module.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Create VHR model (SMP)
        self.vhr_model = CreateVhrModel(self.config)

        # Create satellite model (Galileo + linear head)
        self.sat_model = GalileoLinear(self.config)
        
        
        self.fusion_block = FeatureFusionModule(
            vhr_channels=320,
            sat_channels=self.config["in_dim"],
            fusion_channels = 320,
            num_classes=self.config["num_classes"],
            fusion_method=self.config["fusion_method"],
            use_gca=self.config["use_gated_attn"],
            w_init = self.config["sensor_weight"],
            after_relu=False, 
            spatial = False,

        )

        self.seg_head = nn.Conv2d(16, self.config["num_classes"], kernel_size=1)
        


    def forward(self, vhr_input, galileo_input, dates):
        # 1) VHR encoder features
        vhr_feats = self.vhr_model.encoder(vhr_input)   # list of 5 feature maps
        vhr_feats_fused = [x for x in vhr_feats]           

        # 2) SAT features
        sat_seg_logits, sat_emb, _ = self.sat_model(galileo_input, dates)

        # 3) Resize sat_emb to bottleneck spatial size
        H, W = vhr_feats[-1].shape[-2:]
        sat_emb = F.interpolate(sat_emb, size=(H, W), mode="bilinear", align_corners=False)

        # 4) Fuse ONLY the bottleneck
        fused_bottleneck, _ = self.fusion_block(vhr_feats[-1], sat_emb)

        # 5) Build fused pyramid: same skip connections, fused bottleneck
        vhr_feats_fused[-1] = fused_bottleneck

        # 6) Decode both with SAME decoder + head
        vhr_only_logits = self.vhr_model.segmentation_head(self.vhr_model.decoder([f.detach() for f in vhr_feats]))
        fused_logits    = self.seg_head(self.vhr_model.decoder(vhr_feats_fused))

        # crop if needed
        vhr_only_logits = vhr_only_logits[..., :500, :500]
        fused_logits    = fused_logits[..., :500, :500]

       

        return fused_logits, vhr_only_logits, sat_seg_logits
        
        

class FeatureFusionModelSeparateDecoder(nn.Module):
    """
    Feature-level VHR + SAT fusion model with separate decoder branches.

    The VHR-only auxiliary branch uses the SMP decoder/head owned by
    ``self.vhr_model``. The fused branch uses a deep copy of that decoder/head,
    so fused features have their own decoder parameters instead of only a
    separate segmentation head.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.vhr_model = CreateVhrModel(self.config)
        self.sat_model = GalileoLinear(self.config)

        self.fusion_block = FeatureFusionModule(
            vhr_channels=320,
            sat_channels=self.config["in_dim"],
            fusion_channels=320,
            num_classes=self.config["num_classes"],
            fusion_method=self.config["fusion_method"],
            use_gca=self.config["use_gated_attn"],
            w_init=self.config["sensor_weight"],
        )

        self.fused_decoder = copy.deepcopy(self.vhr_model.decoder)
        self.fused_segmentation_head = copy.deepcopy(self.vhr_model.segmentation_head)

    def forward(self, vhr_input, galileo_input, dates):
        vhr_feats = self.vhr_model.encoder(vhr_input)
        vhr_feats_fused = [x for x in vhr_feats]

        sat_seg_logits, sat_emb, _ = self.sat_model(galileo_input, dates)

        H, W = vhr_feats[-1].shape[-2:]
        sat_emb = F.interpolate(sat_emb, size=(H, W), mode="bilinear", align_corners=False)

        fused_bottleneck, _ = self.fusion_block(vhr_feats[-1], sat_emb)
        vhr_feats_fused[-1] = fused_bottleneck

        vhr_only_logits = self.vhr_model.segmentation_head(
            self.vhr_model.decoder(vhr_feats)
        )
        fused_logits = self.fused_segmentation_head(
            self.fused_decoder(vhr_feats_fused)
        )

        vhr_only_logits = vhr_only_logits[..., :500, :500]
        fused_logits = fused_logits[..., :500, :500]



        return fused_logits, vhr_only_logits, sat_seg_logits
