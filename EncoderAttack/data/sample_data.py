from . import ImageData

class SampleData:
    def __init__(self, image_data, sample_id, sample_dataset = None):
        self.image_data = image_data
        self.sample_id = sample_id
        self.sample_dataset = sample_dataset
    
    @property
    def start_latent(self):
        return self.sample_dataset.start_latents[self.sample_id:self.sample_id+1] if self.sample_dataset else None

    @property
    def prompt_embed(self):
        return self.sample_dataset.prompt_embeds[self.sample_id:self.sample_id+1] if self.sample_dataset else None

    @property
    def gan_w(self):
        return self.sample_dataset.gan_ws[self.sample_id:self.sample_id+1] if self.sample_dataset else None

    @property
    def image(self):
        return self.image_data.image
    
    @property
    def label(self):
        return self.image_data.label

    @property
    def label_text_embedding(self):
        return self.image_data.label_text_embedding

    @property
    def image_id(self):
        return self.image_data.image_id

    @property
    def label_id(self):
        return self.image_data.label_id

    @property
    def image_encoding(self):
        return self.image_data.image_encoding

    @property
    def image_dataset(self):
        return self.image_data.dataset
    
    def encode_image(self, encoder):
        self.image_data.encode_image(encoder)
        
    def embed_text(self, embedder_tokenizer):
        self.image_data.embed_text(embedder_tokenizer)