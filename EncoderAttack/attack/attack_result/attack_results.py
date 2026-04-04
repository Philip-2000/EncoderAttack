import os
from ...data import SampleData, SampleDataset
class AttackResults(list):
    def __init__(self, attack_results_batch : 'AttackResultsBatch', sample_data : SampleData):
        self.attack_results_batch : 'AttackResultsBatch' = attack_results_batch
        self.sample_data : SampleData = sample_data
        from . import AttackResult
        for _ in range(attack_results_batch.epochs): self.append(AttackResult(self, _, None, None, None, None))
    
    @property
    def attack_process(self):
        return self.attack_results_batch.attack_process
    
    
    def to_dict(self):
        return [attack_result.to_dict() for attack_result in self]
    
    def from_dict(self, data):
        attack_results_data = data
        from . import AttackResult
        for attack_result_data in attack_results_data:
            attack_result = AttackResult.from_dict(attack_result_data)
            self.append(attack_result)
    
    @property
    def encoder(self):
        return self.attack_process.encoder
    
    @property
    def generator(self):
        return self.attack_process.generator

    @property
    def evaluator(self):
        return self.attack_process.evaluator

# from ..attack_process import AttackProcess
class AttackResultsBatch(list):
    def __init__(self, attack_process : 'AttackProcess', sample_dataset : SampleDataset):
        self.attack_process : 'AttackProcess' = attack_process
        self.sample_dataset : SampleDataset = sample_dataset
        for sample_data in self.sample_dataset:
            attack_results = AttackResults(self, sample_data)
            self.append(attack_results)
            
    @property
    def name(self):
        return f"{self.encoder.name}_{self.generator.name}_{self.evaluator.name}_attack_results_batch"

    @property
    def length(self):
        return len(self.sample_dataset)

    @property
    def file_path(self):
        from EncoderAttack import work_dir
        return os.path.join(work_dir, "attack_results_batch", self.file_name)

    @property
    def file_name(self):
        return f"{self.name}.npz"
    
    def to_dict(self):
        return {
            "encoder_name": self.encoder.name,
            "generator_name": self.generator.name,
            "evaluator_name": self.evaluator.name,
            "attack_results_batch": [attack_results.to_dict() for attack_results in self]
        }
        
    def save_npz(self):
        from numpy import savez_compressed
        data = self.to_dict()
        file_path = self.file_path
        savez_compressed(file_path, **data)
    
    def save(self):
        return self.save_npz()
    
    def from_dict(self, data):
        encoder_name = data["encoder_name"]
        generator_name = data["generator_name"]
        evaluator_name = data["evaluator_name"]
        attack_results_batch = data["attack_results_batch"]

        assert encoder_name == self.encoder.name, f"Encoder name mismatch: {encoder_name} != {self.encoder.name}"
        assert generator_name == self.generator.name, f"Generator name mismatch: {generator_name} != {self.generator.name}"
        assert evaluator_name == self.evaluator.name, f"Evaluator name mismatch: {evaluator_name} != {self.evaluator.name}"

        # from . import AttackResults
        for attack_results_data in attack_results_batch:
            attack_results = AttackResults.from_dict(attack_results_data)
            self.append(attack_results)
    
    def load_npz(self):
        from numpy import load
        file_path = self.file_path
        data = load(file_path, allow_pickle=True)
        self.from_dict(data)
    
    def load(self):
        return self.load_npz()
    
    @property
    def epochs(self):
        return self.attack_process.epochs
    
    @property
    def encoder(self):
        return self.attack_process.encoder

    @property
    def generator(self):
        return self.attack_process.generator
    
    @property
    def evaluator(self):
        return self.attack_process.evaluator
    
    