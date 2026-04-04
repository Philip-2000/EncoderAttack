#Refered to https://github.com/NVlabs/stylegan3/blob/main/gen_images.py

import io
import os
import sys
import numpy as np
import torch

from . import Generator

class GanGenerator(Generator):
    """GAN-based generator for adversarial example generation."""
    
    def __init__(self):
        super().__init__()
        self.name = "GanGenerator"
        # Initialize GAN components here (e.g., generator and discriminator networks)
        sys.path.append(os.path.join(os.path.dirname(__file__), 'stylegan3')) 
        from .stylegan3 import legacy
        from EncoderAttack import stylegan_pkl, attack_device_str
        with io.BytesIO(open(stylegan_pkl, "rb").read()) as f:
            self.model = legacy.load_network_pkl(f)['G_ema'].to(attack_device_str) # type: ignore
        self.device = attack_device_str
        
        self.label = torch.zeros([1, self.model.c_dim], device=self.device)
        self.model.synthesis.input.transform.copy_(torch.eye(3))
        
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, *args, **kwargs): #compatible with the other version of generator.
        return self.generate(*args, **kwargs)
    
    def generate(self, w):
        """Generate adversarial examples using the GAN."""
        
        img = self.model(w, self.label.expand(w.shape[0], -1), truncation_psi=1.0, noise_mode='const')
        # img: type=torch.Tensor; dim_order=(B, C, H, W); value_range=[-1, 1]
        img = img*0.5 + 0.5 # [-1, 1] -> [0, 1]
        # img: type=torch.Tensor; dim_order=(B, C, H, W); value_range=[0, 1]
        return img.clamp(0, 1)
    
    def forward(self, sample_dataset_slice, encoder, generate_image=True, encode_image=True):
        w = torch.cat([sample_data.gan_w for sample_data in sample_dataset_slice], dim=0)
        if generate_image:
            images = self.generate(w)
        if encode_image:
            image_encodings = encoder.encode(images, dim_order="BCHW", data_range=(0, 1))
        return images, image_encodings, None, w
