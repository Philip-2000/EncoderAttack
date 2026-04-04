from .random_status import RandomStatus
import torch
class DiffusionStatus(RandomStatus):
    def __init__(self, sample_dataset):
        super().__init__(sample_dataset)
        
        from EncoderAttack import attack_device_str
        self.start_latents=torch.randn(self.start_latents_shape, device=attack_device_str, requires_grad=True).to(attack_device_str)
        self.start_latents_optimizer=torch.optim.Adam([self.start_latents], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    
        self.prompt_embeds=torch.randn(self.prompt_embeds_shape, device=attack_device_str).to(attack_device_str) * 0.01
        self.prompt_embeds.requires_grad_(True)
        self.prompt_embeds_optimizer=torch.optim.Adam([self.prompt_embeds], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    
    @property
    def start_latents_shape(self):
        return (len(self), 4, 64, 64)
    
    @property
    def prompt_embeds_shape(self):
        return (len(self), 77, 768)
    
    def update(self, loss):
        self.start_latents_optimizer.step()
        self.start_latents_optimizer.zero_grad()
        self.prompt_embeds_optimizer.step()
        self.prompt_embeds_optimizer.zero_grad()
        loss.backward()
        
    @property
    def sample_data_per_image(self):
        return self.sample_dataset.sample_data_per_image
            
    def initialize_noise(self, attack_process):
        from tqdm import tqdm
        from EncoderAttack import attack_device_str
        
        for image_start_id in tqdm(range(0,len(self),self.sample_data_per_image)):
            
            start_latents = torch.randn(attack_process.initial_rate*self.sample_data_per_image, *self.start_latents_shape[1:], device=attack_device_str, requires_grad=False).to(attack_device_str)
            prompt_embeds = torch.randn(attack_process.initial_rate*self.sample_data_per_image, *self.prompt_embeds_shape[1:], device=attack_device_str).to(attack_device_str) * 0.01
            prompt_embeds.requires_grad_(False)
            
            images = attack_process.generator.generate(start_latents, prompt_embeds)
            # print(type(images), images.shape, images.dtype, images.min().item(), images.max().item())
            image_encodings = attack_process.encoder.encode(images, dim_order="BCHW", data_range=(0, 1))

            #find the "sample_data_per_image" noise and text_embedding that generate the closest image encoding to the real image encoding
            real_image_encoding = self.sample_dataset[image_start_id].image_encoding  #attack_process.encoder.encode(self.sample_dataset[image_start_id].image)
            distances = [((image_encoding - real_image_encoding)**2).sum().item() for image_encoding in image_encodings]
            closest_indices = sorted(range(len(distances)), key=lambda i: distances[i])[:self.sample_data_per_image]
            
            
            for idx, closest_index in enumerate(closest_indices):
                self.start_latents[image_start_id + idx].data.copy_(start_latents[closest_index].detach())
                # self.start_latents[image_start_id + idx].requires_grad = True
                self.prompt_embeds[image_start_id + idx].data.copy_(prompt_embeds[closest_index].detach())
                # self.prompt_embeds[image_start_id + idx].requires_grad = True
        
        self.start_latents.requires_grad_(True)
        self.prompt_embeds.requires_grad_(True)
        self.start_latents_optimizer = torch.optim.Adam([self.start_latents], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
        self.prompt_embeds_optimizer = torch.optim.Adam([self.prompt_embeds], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    