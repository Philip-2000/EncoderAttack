import os

dataset_dir_path = os.path.join("/mnt", "data", "raw_data")

# dino_model_dir = os.path.join("/mnt", "data", "models", "DINOv3-ViT-l16")
dino_model_dir = os.path.join("/mnt", "data", "models", "DINOv3-ViT-s16")


# pe_config_name = "PE-Spatial-G14-448"
pe_config_name = "PE-Spatial-T16-512"
pe_checkpoint_path = os.path.join("/mnt", "data", "models", pe_config_name, f"{pe_config_name}.pt")

diffusion_model_dir = os.path.join("/mnt", "data", "models")
diffusion_model_repo = "runwayml/stable-diffusion-v1-5"

work_dir = os.path.join("/mnt", "data", "yl", "W", "EncoderAttack", "work_dir")
visualize_dir = os.path.join("/mnt", "data", "yl", "W", "EncoderAttack", "visualize")
os.makedirs(work_dir, exist_ok=True)
os.makedirs(visualize_dir, exist_ok=True)


from .data import ImageData, ImageNetImageData, ImageDataset, ImageNetImageDataset, SampleData, SampleDataset