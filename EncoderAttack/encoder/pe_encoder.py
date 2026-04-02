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

    def __init__(self, device: torch.device, config_name: str = None, checkpoint_path: str = None) -> None:
        super().__init__()
        self.name = "PEEncoder"
        self.device = device
        from . import pe_config_name, pe_checkpoint_path
        config_name = config_name or pe_config_name
        checkpoint_path = checkpoint_path or pe_checkpoint_path
        pe_module = importlib.import_module("core.vision_encoder.pe")
        self.model = pe_module.VisionTransformer.from_config(
            config_name,
            pretrained=True,
            checkpoint_path=checkpoint_path,
        ).to(device)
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

        # PE follows CLIP-like normalization.
        self.register_buffer(
            "mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
            persistent=False,
        )
        
        #CAUTION! How does the ChatGPT know about the actual values of the mean and std?
        #Are you sure these values are correct? I found them in the PE codebase, but I want to confirm with you.
        #If these values are incorrect, the encoder may not work properly. Please double-check and confirm that these mean and std values are correct for the PE model you are using.
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)

    def preprocess_tensor(self, images: torch.Tensor) -> torch.Tensor:
        from torchvision import transforms as T
        t = T.Compose([
            # T.Resize(self.model.image_size, interpolation=T.InterpolationMode.BILINEAR),
            # T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], inplace=True),
        ])
        return t(images)
        # if not (isinstance(images, list)): images = [images]
        # images = torch.stack([torch.from_numpy(np.array(image)).float() / 255.0 for image in images], dim=0).to(self.device)
        return self.preprocessor(images).unsqueeze(0).to(self.device)
        raise NotImplementedError("PEEncoder.preprocess_tensor is buggy currently. Please check the code and fix it before using.")
        if not (isinstance(images, list) or isinstance(images, torch.Tensor)): images = [images]
        images = torch.stack([torch.from_numpy(np.array(image)).float() / 255.0 for image in images], dim=0).to(self.device)
        x = (images + 1.0) * 0.5
        x = x.clamp(0.0, 1.0)
        x = F.interpolate(x, size=self.image_size, mode="bicubic", align_corners=False)
        x = (x - self.mean) / self.std
        return x
    
    def preprocess_pil_image(self, pil_image) -> torch.Tensor:
        image = self.preprocessor(pil_image).unsqueeze(0).to(self.device)
        return image
    
    def __call__(self, *args, **kwargs): #compatible with the other version of encoder.
        return self.encode(*args, **kwargs)

    def encode(self, images: torch.Tensor | list[PIL.Image]) -> torch.Tensor:
        """Return image embedding with shape [B, D] via token average pooling."""
        # print(type(images))
        if isinstance(images, PIL.Image.Image):
            images = self.preprocess_pil_image(images)
        # elif isinstance(images, list) and all(isinstance(img, PIL.Image.Image) for img in images):
            # images = self.preprocess_pil_image(images)
        elif isinstance(images, torch.Tensor):
            images = self.preprocess_tensor(images)
        else:
            raise ValueError(f"Unsupported image input type: {type(images)}")
        
        tokens = self.model(images)
        return tokens
        return tokens.mean(dim=1)

    # @torch.no_grad()
    # def encode_pil_image(self, pil_image) -> torch.Tensor:
    #     """Encode one PIL image for target feature extraction."""
    #     image = TF.pil_to_tensor(pil_image.convert("RGB")).to(self.device).float() / 255.0

    #     image = image.unsqueeze(0)
    #     image = F.interpolate(image, size=self.image_size, mode="bicubic", align_corners=False)
    #     image = (image - self.mean) / self.std
    #     tokens = self.model(image)
    #     return tokens.mean(dim=1)
