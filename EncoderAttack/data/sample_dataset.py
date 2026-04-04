
import torch
from PIL import Image
from .image_dataset import ImageDataset
class SampleDataset(list):
    def __init__(self, image_dataset : ImageDataset, sample_data_per_image : int = 8):
        from . import SampleData
        self.image_dataset = image_dataset    
        for image_data in self.image_dataset:
            for i in range(sample_data_per_image):
                self.append(SampleData(image_data, len(self), self))
        self.sample_data_per_image = sample_data_per_image

        self.random_status = None
    
    @property
    def start_latents(self):
        return self.random_status.start_latents if self.random_status and hasattr(self.random_status, "start_latents") else None
    
    @property
    def prompt_embeds(self):
        return self.random_status.prompt_embeds if self.random_status and hasattr(self.random_status, "prompt_embeds") else None
    
    @property
    def gan_ws(self):
        return self.random_status.gan_ws if self.random_status and hasattr(self.random_status, "gan_ws") else None
    
    def update(self, loss):
        self.random_status.update(loss)
        # self.start_latents_optimizer.step()
        # self.start_latents_optimizer.zero_grad()
        # loss.backward()
        # self.prompt_embeds_optimizer.step()
        # self.prompt_embeds_optimizer.zero_grad()
        
    @property
    def label_list(self):
        return self.image_dataset.label_list
    
    @property
    def labels_cnt(self):
        return self.image_dataset.labels_cnt
    
    @property
    def images_per_label(self):
        return self.image_dataset.images_per_label
    
    def encode_image(self, encoder):
        for sample_data in self: sample_data.encode_image(encoder)
            
    def embed_text(self, embedder_tokenizer):
        for sample_data in self: sample_data.embed_text(embedder_tokenizer)
        self.image_dataset.embed_label(embedder_tokenizer)

    def initialize_noise(self, attack_process):
        if attack_process.generator.name.lower().find("diffusion") >= 0:
            from .random_status import DiffusionStatus
            self.random_status = DiffusionStatus(self)
        elif attack_process.generator.name.lower().find("gan") >= 0:
            from .random_status import GanStatus
            self.random_status = GanStatus(self)
        else:
            raise ValueError(f"Unknown generator type: {attack_process.generator.name}")
        self.random_status.initialize_noise(attack_process)