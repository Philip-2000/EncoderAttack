import numpy as np
import PIL

from . import Encoder
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import importlib



class PEEncoder(Encoder):
    """Pathology Encoder (PE) wrapper with differentiable preprocessing."""

    def __init__(self, config_name: str = None, checkpoint_path: str = None) -> None:
        super().__init__()
        self.name = "PEEncoder"
        from . import pe_config_name, pe_checkpoint_path, attack_device_str
        config_name = config_name or pe_config_name
        checkpoint_path = checkpoint_path or pe_checkpoint_path
        self.device = attack_device_str
        pe_module = importlib.import_module("core.vision_encoder.pe")
        self.model = pe_module.VisionTransformer.from_config(config_name, pretrained=True, checkpoint_path=checkpoint_path,).to(attack_device_str)
        self.model.eval()
        
        transform_module = importlib.import_module("core.vision_encoder.transforms")
        self.preprocessor = transform_module.get_image_transform(self.model.image_size)

        for p in self.model.parameters():
            p.requires_grad_(False)

        image_size = self.model.image_size
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = tuple(image_size)
        
        self.register_buffer(
            "mean",
            torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1),
            persistent=False,
        )
        
        #CAUTION! How does the ChatGPT know about the actual values of the mean and std?
        #Are you sure these values are correct? I found them in the PE codebase, but I want to confirm with you.
        #If these values are incorrect, the encoder may not work properly. Please double-check and confirm that these mean and std values are correct for the PE model you are using.
        self.mean = self.mean.to(attack_device_str)
        self.std = self.std.to(attack_device_str)
        
    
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
        
        tokens = self.model(image_data_torch)
        if single: tokens = tokens[0]
        # print("type(tokens):", type(tokens), "tokens.shape:", tokens.shape, "tokens.dtype:", tokens.dtype)
        # tokens: type=torch.Tensor; dim_order=(1025, 192) or (B, 1025, 192); dtype=torch.float32
        return tokens
    
    # def encode(self, images: torch.Tensor | list[PIL.Image]) -> torch.Tensor:
    #     """Return image embedding with shape [B, D] via token average pooling."""
    #     # print(type(images))
    #     if isinstance(images, PIL.Image.Image):
    #         images = self.preprocess_pil_image(images)
    #     # elif isinstance(images, list) and all(isinstance(img, PIL.Image.Image) for img in images):
    #         # images = self.preprocess_pil_image(images)
    #     elif isinstance(images, torch.Tensor):
    #         images = self.preprocess_tensor(images)
    #     else:
    #         raise ValueError(f"Unsupported image input type: {type(images)}")
        
    #     tokens = self.model(images)
    #     return tokens
    #     return tokens.mean(dim=1)

    # @torch.no_grad()
    # def encode_pil_image(self, pil_image) -> torch.Tensor:
    #     """Encode one PIL image for target feature extraction."""
    #     image = TF.pil_to_tensor(pil_image.convert("RGB")).to(self.device).float() / 255.0

    #     image = image.unsqueeze(0)
    #     image = F.interpolate(image, size=self.image_size, mode="bicubic", align_corners=False)
    #     image = (image - self.mean) / self.std
    #     tokens = self.model(image)
    #     return tokens.mean(dim=1)
