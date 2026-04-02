from PIL import Image

from EncoderAttack.encoder import encoder

class ImageData:
    def __init__(self, image: Image.Image, label: str, image_id: str, image_dataset = None):
        self.image = image
        self.label = label
        self.label_text_embedding = None
        self.image_id = image_id
        self.image_encoding = None
        self.dataset = image_dataset
    
    def encode_image(self, encoder):
        if self.image_encoding is None:
            self.image_encoding = encoder.encode(self.image)

    def embed_text(self, func):#embedder_tokenizer):
        self.label_text_embedding = func(prompt=self.label)[0]
        return
        if self.label_text_embedding is None:
            """
            inputs = tokenizer(["a photo of a cat", "a photo of a dog"], padding=True, return_tensors="pt")

            outputs = model(**inputs)
            last_hidden_state = outputs.last_hidden_state
            pooled_output = outputs.pooler_output
        """
            embedder, tokenizer = embedder_tokenizer
            inputs = tokenizer([self.label], padding=True, return_tensors="pt").to(embedder.device)
        
            self.label_text_embedding = embedder(**inputs).pooler_output #.last_hidden_state
            


class ImageNetImageData(ImageData):
    def __init__(self, image: Image.Image, label: str, image_id: str, image_dataset = None):
        super().__init__(image, label, image_id, image_dataset)

    @property
    def label_id(self):
        return self.dataset.label_list.index(self.label)

    