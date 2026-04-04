from . import Encoder
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoImageProcessor, AutoModel
import PIL

class DinoEncoder(Encoder):
    """DINOv3 image encoder wrapper.

    """

    def __init__(self, model_dir: str = None) -> None:
        super().__init__()
        self.name = "DinoEncoder"
        from . import dino_model_dir, attack_device_str
        model_dir = model_dir or dino_model_dir
        self.device = attack_device_str
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(attack_device_str)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

        size = self.processor.size
        # Prefer explicit (height, width), otherwise fallback to shortest edge.
        if "height" in size and "width" in size:
            self.image_size = (int(size["height"]), int(size["width"]))
        else:
            shortest = int(size.get("shortest_edge", 224))
            self.image_size = (shortest, shortest)

        mean = self.processor.image_mean
        std = self.processor.image_std
        
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        
        self.mean = self.mean.to(attack_device_str)
        self.std = self.std.to(attack_device_str)
        
        self.mean_list = [float(x) for x in mean]
        self.std_list = [float(x) for x in std]
    
    def __call__(self, *args, **kwargs): #compatible with the other version of encoder.
        return self.encode(*args, **kwargs)
    
    def preprocess(self, images: torch.Tensor | list[torch.Tensor] | list[PIL.Image.Image] | PIL.Image.Image, dim_order: str, data_range: tuple, target_dim_order: str = "BCHW", target_data_range: tuple = (0.0, 1.0)) -> torch.Tensor:
        #images: type=type(images); dim_order=dim_order; data_range=data_range; device=device
        image_data_torch, dim_order, data_range = self.unify_format(images, dim_order, data_range)
        #image_data_torch: type=torch.Tensor; dim_order=dim_order; data_range=data_range; device=device
        image_data_torch = self.unify_dim_range(image_data_torch, dim_order, data_range, target_dim_order=target_dim_order, target_data_range=target_data_range)
        #image_data_torch: type=torch.Tensor; dim_order="BCHW"; data_range=(0.0, 1.0); device=device
        
        image_data_torch = F.interpolate(image_data_torch, size=self.image_size, mode="bicubic", align_corners=False)
        
        image_data_torch = (image_data_torch - self.mean) / self.std
        image_data_torch = image_data_torch.to(self.device)
        return image_data_torch


    def encode(self, images : torch.Tensor | list[torch.Tensor] | list[PIL.Image.Image] | PIL.Image.Image,
               dim_order : str,
               data_range : tuple,
               target_dim_order: str = "BCHW",
               target_data_range: tuple = (0.0, 1.0)):
        single = (type(images) == PIL.Image.Image) or (isinstance(images, torch.Tensor) and len(images.shape) == 3)
        
        #images: type=type(images); dim_order=dim_order; data_range=data_range; device=device
        image_data_torch = self.preprocess(images, dim_order, data_range, target_dim_order, target_data_range)
        #image_data_torch: type=torch.Tensor; dim_order="BCHW"; data_range=(0.0, 1.0); device=device
        
        tokens = self.model(image_data_torch).pooler_output
        # tokens: type=torch.Tensor; 
        # print("type(tokens):", type(tokens), "tokens.shape:", tokens.shape, "tokens.dtype:", tokens.dtype)
        if single: tokens = tokens[0]
        # print("type(tokens):", type(tokens), "tokens.shape:", tokens.shape, "tokens.dtype:", tokens.dtype)
        #tokens: type=torch.Tensor; dim_order=(D,) or (B, D); dtype=torch.float32
        #D=384
        return tokens