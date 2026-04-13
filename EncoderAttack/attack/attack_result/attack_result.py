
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
    
    @property
    def sample_id(self):
        return self.attack_results.sample_id
    
    # @property
    # def file_name(self):
    #     return f"{self.encoder.name}_{self.generator.name}_{self.evaluator.name}_attack_results_sample_{self.sample_id}_epoch_{self.epoch_id}.npz"
    
    @property
    def file_name(self):
        return f"{self.encoder.name}_{self.generator.name}_{self.evaluator.name}_attack_results_sample_{self.sample_id}_epoch_{self.epoch_id}.pt"
    
    @property
    def file_path(self):
        from EncoderAttack import work_dir
        return os.path.join(work_dir, "attack_results", self.file_name)
    
    def to_dict(self):
        return {
            "epoch_id": self.epoch_id,
            "noise": self.noise.detach().cpu().numpy(),
            "image": self.image.detach().cpu().numpy(),
            "text_embedding": self.text_embedding.detach().cpu().numpy() if self.text_embedding is not None else None,
            "image_encoding": self.image_encoding.detach().cpu().numpy(),
            "evaluate_result": self.evaluate_result.result if self.evaluate_result else None
        }
        
    def save_npz(self):
        from numpy import savez_compressed
        data = self.to_dict()
        file_path = self.file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        savez_compressed(file_path, **data)
        
    def save_pt(self):
        data = self.to_dict()
        file_path = self.file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        torch.save(data, file_path)        
        
    def save(self):
        return self.save_pt()
    
    def from_dict(self, data):
        self.epoch_id = data["epoch_id"]
        self.noise = data["noise"]
        self.image = data["image"]
        self.text_embedding = data["text_embedding"]
        self.image_encoding = data["image_encoding"]
        from EncoderAttack.evaluator import EvaluateResult
        self.evaluate_result = EvaluateResult()
        if data["evaluate_result"] is not None: self.evaluate_result.from_dict(data["evaluate_result"])

    def load_npz(self):
        from numpy import load
        file_path = self.file_path
        data = load(file_path, allow_pickle=True)
        self.from_dict(data)
    
    def load_pt(self):
        file_path = self.file_path
        data = torch.load(file_path)
        self.from_dict(data)
    
    def load(self):
        return self.load_pt()

    def update(self, image : torch.Tensor, image_encoding : torch.Tensor, text_embedding : torch.Tensor | None, noise : torch.Tensor):
        self.image = image
        self.image_encoding = image_encoding
        self.text_embedding = text_embedding if text_embedding is not None else None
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
        
    def crash(self):
        # crash the data, only preserve the path
        # self.noise = None
        del self.noise
        # self.image = None
        del self.image
        # self.text_embedding = None
        del self.text_embedding
        # self.image_encoding = None
        del self.image_encoding
        
    
    def save_and_crash(self):
        self.save()
        self.crash()