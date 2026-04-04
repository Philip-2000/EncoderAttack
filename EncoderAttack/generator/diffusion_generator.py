from functools import partial

from . import Generator
import torch

class DiffusionGenerator(Generator):
    """Diffusion-based adversarial example generator."""
    
    def __init__(self, diffusion_model_repo=None, diffusion_model_dir=None, timesteps=20, guidance_scale=7.5):
        super().__init__()
        self.name = "DiffusionGenerator"
        from diffusers import StableDiffusionPipeline
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        from EncoderAttack import attack_device_str
        from . import diffusion_model_repo as DMR, diffusion_model_dir as DMD
        diffusion_model_repo = diffusion_model_repo if diffusion_model_repo is not None else DMR
        diffusion_model_dir = diffusion_model_dir if diffusion_model_dir is not None else DMD

        pipe = StableDiffusionPipeline.from_pretrained(diffusion_model_repo, cache_dir=diffusion_model_dir).to(attack_device_str)
        
        
        from diffusers import DDIMScheduler
        scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        self.unet = pipe.unet
        # self.text_embedder = pipe.text_encoder
        # self.tokenizer = pipe.tokenizer
        self.encode_prompt = partial(pipe.encode_prompt, device=attack_device_str, num_images_per_prompt=1, do_classifier_free_guidance=True)
        self.vae = pipe.vae
        self.scheduler = scheduler
        self.scheduler.set_timesteps(timesteps) # 50 steps for generation, which is a good balance between speed and quality for our purpose.

        for p in self.unet.parameters():
            p.requires_grad_(False)

        for p in self.vae.parameters():
            p.requires_grad_(False)

        self.guidance_scale = guidance_scale

        
    def __call__(self, *args, **kwargs): #compatible with the other version of generator.
        return self.generate(*args, **kwargs)
    
    def generate(self, start_latent, prompt_embed):
        x = start_latent
        for t in self.scheduler.timesteps:
            uncond_embeds = torch.zeros_like(prompt_embed)

            noise_pred_uncond = self.unet(x, t, encoder_hidden_states=uncond_embeds).sample
            noise_pred_text = self.unet(x, t, encoder_hidden_states=prompt_embed).sample

            noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

            x = self.scheduler.step(noise_pred, t, x).prev_sample

        image = self.vae.decode(x / 0.18215).sample
        image = image.clamp(0, 1)
        return image
    
    def forward(self, sample_dataset_slice, encoder, generate_image=True, encode_image=True):
        start_latents = torch.cat([sample_data.start_latent for sample_data in sample_dataset_slice], dim=0)
        prompt_embeds = torch.cat([sample_data.prompt_embed for sample_data in sample_dataset_slice], dim=0)
        if generate_image:
            images = self.generate(start_latents, prompt_embeds)
        # print("type(images):", type(images), "images.shape:", images.shape, "images.dtype:", images.dtype, "images.min():", images.min().item(), "images.max():", images.max().item())
        if encode_image:
            image_encodings = encoder.encode(images, dim_order="BCHW", data_range=(0, 1))
        return images, image_encodings, prompt_embeds, start_latents
        