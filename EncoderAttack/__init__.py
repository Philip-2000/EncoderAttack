import os, torch
from os.path import join as opj, exists as ope, dirname as opd, abspath as opa

device_cnt=torch.cuda.device_count()
attack_device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
other_device_str = f"cuda:{device_cnt-1}" if torch.cuda.is_available() else "cpu"

dataset_dir_path = opj("/mnt", "data", "raw_data")
models_base_dir = opj("/mnt", "data", "models")
work_dir = opj("/mnt", "data", "yl", "W", "EncoderAttack", "work_dir")


dino_model_dir = opj(models_base_dir, "DINOv3-ViT-s16")
# pe_config_name = "PE-Spatial-G14-448"
pe_config_name = "PE-Spatial-T16-512"
pe_checkpoint_path = opj(models_base_dir, pe_config_name, f"{pe_config_name}.pt")

diffusion_model_dir = models_base_dir
diffusion_model_repo = "runwayml/stable-diffusion-v1-5"
stylegan_pkl = opj(opd(work_dir), "stylegan3-r-afhqv2-512x512.pkl")

visualize_dir = opj(opd(work_dir), "visualize")
os.makedirs(work_dir, exist_ok=True)
os.makedirs(visualize_dir, exist_ok=True)

LPIPS_model_path = opj(models_base_dir, "lpips", "alexnet-owt-7be5be79.pth")
ResNet_repo_name = "microsoft/resnet-50"

from .data import ImageData, ImageNetImageData, ImageDataset, ImageNetImageDataset, SampleData, SampleDataset