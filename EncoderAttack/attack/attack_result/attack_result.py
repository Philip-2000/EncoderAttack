
from ...evaluator.evaluator import EvaluateResult
import os
import torch
class AttackResult():
    def __init__(self, attack_results : 'AttackResults', epoch_id : int, noise : torch.Tensor, image : torch.Tensor, text_embedding : torch.Tensor, image_encoding : torch.Tensor):
        self.epoch_id : int = epoch_id
        self.noise : torch.Tensor = noise
        self.image : torch.Tensor = image #type: torch.Tensor, shape: (H, W, C), range: [0, 255]
        self.text_embedding : torch.Tensor = text_embedding
        self.image_encoding : torch.Tensor = image_encoding
        
        self.attack_results : 'AttackResults' = attack_results
        self.evaluate_result : EvaluateResult = None
    
    def to_dict(self):
        return {
            "epoch_id": self.epoch_id,
            "noise": self.noise,
            "image": self.image,
            "text_embedding": self.text_embedding,
            "image_encoding": self.image_encoding,
            "evaluate_result": self.evaluate_result.result if self.evaluate_result else None
        }
    
    def from_dict(self, data):
        self.epoch_id = data["epoch_id"]
        self.noise = data["noise"]
        self.image = data["image"]
        self.text_embedding = data["text_embedding"]
        self.image_encoding = data["image_encoding"]
        from EncoderAttack.evaluator import EvaluateResult
        self.evaluate_result = EvaluateResult()
        if data["evaluate_result"] is not None: self.evaluate_result.from_dict(data["evaluate_result"])

    def update(self, image, image_encoding, text_embedding, noise):
        self.image = image
        self.image_encoding = image_encoding
        self.text_embedding = text_embedding
        self.noise = noise

    @property
    def sample_data(self):
        return self.attack_results.sample_data
    
    @property
    def sample_dataset(self):
        return self.sample_data.sample_dataset
    
    @property
    def image_dataset(self):
        return self.sample_data.image_dataset
    
    @property
    def gt_label_text(self):
        return self.sample_data.label

    @property
    def gt_label_id(self):
        return self.sample_data.label_id
    
    @property
    def gt_label_embedding(self):
        return self.sample_data.label_text_embedding
    
    def find_closest_label_id(self, label_embedding):
        import torch
        from torch.nn import functional as F
        mse_losses = [F.mse_loss(label_embedding, label_embedding_gt) for label_embedding_gt in self.image_dataset.label_embedding_list]
        closest_label_id = int(torch.argmin(torch.stack(mse_losses)).item())
        if closest_label_id >= self.image_dataset.labels_cnt: closest_label_id = self.image_dataset.labels_cnt
        return closest_label_id
    
    def find_closest_label_text(self, label_embedding):
        closest_label_id = self.find_closest_label_id(label_embedding)
        return self.image_dataset.label_list[closest_label_id]

    @property
    def gt_image(self):
        return self.sample_data.image
    
    @property
    def gt_image_encoding(self):
        return self.sample_data.image_encoding

    @property
    def encoder(self):
        return self.attack_results.encoder
    
    @property
    def generator(self):
        return self.attack_results.generator

    @property
    def evaluator(self):
        return self.attack_results.evaluator
        
        