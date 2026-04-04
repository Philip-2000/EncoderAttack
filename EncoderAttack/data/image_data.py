from PIL import Image
import torch

from EncoderAttack.encoder import encoder
from .image_dataset import ImageDataset

class ImageData:
    def __init__(self, image: torch.Tensor, label: str, image_id: str, image_dataset: ImageDataset = None):
        self.image: torch.Tensor = image #type: torch.Tensor, shape: (H, W, C), range: [0, 255]
        # print(type(self.image), self.image.shape)
        self.label: str = label
        self.label_text_embedding: torch.Tensor = None
        self.image_id: str = image_id
        self.image_encoding: torch.Tensor = None
        self.dataset = image_dataset
    
    def encode_image(self, encoder):
        if self.image_encoding is None:
            self.image_encoding = encoder.encode(self.image, dim_order="HWC", data_range=(0.0, 255.0))

    def embed_text(self, func):#embedder_tokenizer):
        self.label_text_embedding = func(prompt=self.label)[0].squeeze(0)

class ImageNetImageData(ImageData):
    def __init__(self, image: Image.Image, label: str, image_id: str, image_dataset: ImageDataset = None):
        super().__init__(image, label, image_id, image_dataset)

    @property
    def label_id(self):
        return self.dataset.label_list.index(self.label)

    