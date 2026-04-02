
import torch

class SampleDataset(list):
    def __init__(self, image_dataset, sample_data_per_image=8):
        from . import SampleData
        self.image_dataset = image_dataset    
        for image_data in self.image_dataset:
            for i in range(sample_data_per_image):
                self.append(SampleData(image_data, len(self), self))
        self.sample_data_per_image = sample_data_per_image

        self.start_latents=torch.randn(len(self), 4, 64, 64, device="cuda", requires_grad=True).to("cuda")
        self.start_latents_optimizer=torch.optim.Adam([self.start_latents], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    
        self.prompt_embeds=torch.randn(len(self), 77, 768, device="cuda").to("cuda") * 0.01
        self.prompt_embeds.requires_grad_(True)
        self.prompt_embeds_optimizer=torch.optim.Adam([self.prompt_embeds], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    
    def update(self, loss):
        self.start_latents_optimizer.step()
        self.start_latents_optimizer.zero_grad()
        loss.backward()
        self.prompt_embeds_optimizer.step()
        self.prompt_embeds_optimizer.zero_grad()
        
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
        for sample_data in self:
            sample_data.encode_image(encoder)
            
    def embed_text(self, embedder_tokenizer):
        for sample_data in self:
            sample_data.embed_text(embedder_tokenizer)
        
        self.image_dataset.embed_label(embedder_tokenizer)

    def initialize_noise(self, attack_process):
        from tqdm import tqdm
        
        for image_start_id in tqdm(range(0,len(self),self.sample_data_per_image)):
            
            start_latents = torch.randn(attack_process.initial_rate*self.sample_data_per_image, 4, 64, 64, device="cuda", requires_grad=False).to("cuda")
            prompt_embeds = torch.randn(attack_process.initial_rate*self.sample_data_per_image, 77, 768, device="cuda").to("cuda") * 0.01
            prompt_embeds.requires_grad_(False)
            
            images = attack_process.generator.generate(start_latents, prompt_embeds)
            image_encodings = attack_process.encoder.encode(images)

            #find the "sample_data_per_image" noise and text_embedding that generate the closest image encoding to the real image encoding
            real_image_encoding = attack_process.encoder.encode(self[image_start_id].image)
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