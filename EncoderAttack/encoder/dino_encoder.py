from . import Encoder
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoImageProcessor, AutoModel


class DinoEncoder(Encoder):
    """DINOv3 image encoder wrapper.

    """

    def __init__(self, device: torch.device, model_dir: str = None) -> None:
        super().__init__()
        self.name = "DinoEncoder"
        self.device = device
        from . import dino_model_dir
        model_dir = model_dir or dino_model_dir
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(device)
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
        
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)

    def preprocess_tensor(self, images) -> torch.Tensor:
        #images is PIL.Image, should convert to tensor and preprocess.
        if not isinstance(images, torch.Tensor):
            if not (isinstance(images, list) or isinstance(images, torch.Tensor)): images = [images]
            images = torch.stack([torch.from_numpy(np.array(image)).float() / 255.0 for image in images], dim=0).to(self.device)
        x = (images + 1.0) * 0.5
        x = x.clamp(0.0, 1.0)
        
        # print(self.mean.shape, self.std.shape, x.shape)
        #from B, H, W, C to B, C, H, W
        if x.shape[3] == 3:
            x = x.permute(0, 3, 1, 2)
        elif x.shape[1] == 3:
            pass
        else:
            raise ValueError(f"Unexpected image shape: {x.shape}")
    
        # print(self.mean.shape, self.std.shape, x.shape)
        x = F.interpolate(x, size=self.image_size, mode="bicubic", align_corners=False)
        
        # print(self.mean.shape, self.std.shape, x.shape)
        x = (x - self.mean) / self.std
        return x
    
    def __call__(self, *args, **kwargs): #compatible with the other version of encoder.
        return self.encode(*args, **kwargs)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Return image embedding with shape [B, D]."""
        pixel_values = self.preprocess_tensor(images)
        outputs = self.model(pixel_values=pixel_values)

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output

        # CLS token fallback for ViT-like backbones.
        return outputs.last_hidden_state[:, 0, :]

    # @torch.no_grad()
    # def encode_pil_image(self, pil_image) -> torch.Tensor:
    #     """Encode one PIL image for target feature extraction."""
    #     inputs = self.processor(images=pil_image, return_tensors="pt")
    #     pixel_values = inputs["pixel_values"].to(self.device)
    #     outputs = self.model(pixel_values=pixel_values)

    #     if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
    #         return outputs.pooler_output
    #     return outputs.last_hidden_state[:, 0, :]