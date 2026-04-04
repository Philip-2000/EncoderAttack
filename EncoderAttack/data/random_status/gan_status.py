import torch

from .random_status import RandomStatus

class GanStatus(RandomStatus):
    def __init__(self, sample_dataset):
        super().__init__(sample_dataset)
        from EncoderAttack import attack_device_str
        
        self.gan_ws=torch.randn(self.gan_ws_shape, device=attack_device_str, requires_grad=True).to(attack_device_str)
        self.gan_ws_optimizer=torch.optim.Adam([self.gan_ws], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)

    @property
    def gan_ws_shape(self):
        return (len(self), 512)
    
    def update(self, loss):
        self.gan_ws_optimizer.step()
        self.gan_ws_optimizer.zero_grad()
        loss.backward()
    
    @property
    def sample_data_per_image(self):
        return self.sample_dataset.sample_data_per_image
    
    def initialize_noise(self, attack_process):
        from tqdm import tqdm
        from EncoderAttack import attack_device_str
        
        for image_start_id in tqdm(range(0,len(self),self.sample_data_per_image)):
            
            gan_ws = torch.randn(attack_process.initial_rate*self.sample_data_per_image, *self.gan_ws_shape[1:], device=attack_device_str, requires_grad=False).to(attack_device_str)
            
            images = attack_process.generator.generate(gan_ws)
            image_encodings = attack_process.encoder.encode(images, dim_order="BCHW", data_range=(0, 1))

            #find the "sample_data_per_image" noise and text_embedding that generate the closest image encoding to the real image encoding
            real_image_encoding = self.sample_dataset[image_start_id].image_encoding  #attack_process.encoder.encode(self.sample_dataset[image_start_id].image)
            distances = [((image_encoding - real_image_encoding)**2).sum().item() for image_encoding in image_encodings]
            closest_indices = sorted(range(len(distances)), key=lambda i: distances[i])[:self.sample_data_per_image]
            
            
            for idx, closest_index in enumerate(closest_indices):
                self.gan_ws[image_start_id + idx].data.copy_(gan_ws[closest_index].detach())
        
        self.gan_ws.requires_grad_(True)
        self.gan_ws_optimizer = torch.optim.Adam([self.gan_ws], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)