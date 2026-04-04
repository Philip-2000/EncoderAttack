from PIL import Image
import torch
import os, tqdm, numpy as np
import torchvision.transforms as transforms

class ImageDataset(list):
    def __init__(self):
        from . import ImageData
        pass

class ImageNetImageDataset(ImageDataset):
    def __init__(self, path=None, labels_cnt=32, images_per_label=4):
        
        from . import dataset_dir_path
        if path is None: path=os.path.join(dataset_dir_path, "mini-imagenet")
        from datasets import load_dataset
        self.ds = load_dataset(path, split="test")
        
        self.name = "ImageNetImageDataset"
        
        #it's currently 5000 images in 100 labels (each label has 50 images, continuously, i.e. 0*50, 1*50, 2*50, ..., 99*50), which is 
        # that's too much
        # I think 16 labels with 4 images each is enough? and each 4 sample_data is for each image
        # so there will be 16*4=64 images in this ImageNetImageDataset, and 64*4=256 sample_data in SampleDataset
        # although it sounds still too much, but I think it's better to have more data for training the encoder, and we can always reduce the number of images later if needed
        
        imagenet_original_label_cnt = 100
        imagenet_original_images_per_label = 50
        
        self.label_list : list[str] = open(os.path.join(path, "imagenet_labels.txt")).read().splitlines()
        self.label_embedding_list : list[torch.Tensor] = [None] * len(self.label_list)
        for _ in range(imagenet_original_label_cnt*imagenet_original_images_per_label):
            assert self.ds[_]['label'] == _//imagenet_original_images_per_label, f"label mismatch: {self.ds[_]['label']} != {_//imagenet_original_images_per_label}"
        
        self.ds = self.ds.select([i*imagenet_original_images_per_label+j for i in range(labels_cnt) for j in range(images_per_label)])
        
        # print(self.ds[0])
        #load the self.ds[0]['image'] as a PIL.Image object, and store it in self[0] ( self is a dict of ImageNetImageData, and ImageNetImageData is a subclass of ImageData, which has an attribute image, label, id, noise)
        #it is currently <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=500x439 at 0x7F08D6265090>
        
        from . import ImageNetImageData
        # t = transforms.Compose([
        #     transforms.ToTensor(),
        #     transforms.Permute((1, 2, 0)), # (C, H, W) -> (H, W, C)
        # ])
        
        #torch.from_numpy(np.array(pic, mode_to_nptype.get(pic.mode, np.uint8), copy=True))
        
        for i in tqdm.tqdm(range(len(self.ds))):
            self.append(ImageNetImageData(
                torch.from_numpy(np.array(self.ds[i]['image'].convert("RGB"))),
                self.label_list[self.ds[i]['label']], str(i), self))
            
        self.labels_cnt : int = labels_cnt
        self.images_per_label : int = images_per_label
        
    def embed_label(self, func):
        for i, label in enumerate(self.label_list): self.label_embedding_list[i] = func(prompt=label)[0]