class Experiment:
    def __init__(self, encoder_name="DinoEncoder", generator_name="DiffusionGenerator", **kwargs):
        import torch
        if encoder_name == "DinoEncoder":
            from EncoderAttack.encoder import DinoEncoder
            self.encoder = DinoEncoder()
        elif encoder_name == "PEEncoder":
            from EncoderAttack.encoder import PEEncoder
            self.encoder = PEEncoder()
        else:
            raise ValueError(f"Unsupported encoder: {encoder_name}")
        
        
        if generator_name == "DiffusionGenerator":
            from EncoderAttack.generator import DiffusionGenerator
            timesteps = kwargs.get("timesteps", 20)
            guidance_scale = kwargs.get("guidance_scale", 7.5)
            self.generator = DiffusionGenerator(timesteps=timesteps, guidance_scale=guidance_scale)
        elif generator_name == "GanGenerator":
            from EncoderAttack.generator import GanGenerator
            self.generator = GanGenerator()
        else:
            raise ValueError(f"Unsupported generator: {generator_name}")
        
        
        from EncoderAttack.evaluator import Evaluator, Visualizer
        self.evaluator = Evaluator()
        self.visualizer = Visualizer()
        
        from EncoderAttack.attack.attack_process import AttackProcess
        self.attack_process = AttackProcess(self.encoder, self.generator, self.evaluator, self.visualizer, **kwargs)
        
        from EncoderAttack.data import SampleDataset, ImageNetImageDataset
        
        labels_cnt = kwargs.get("labels_cnt", 32)
        images_per_label = kwargs.get("images_per_label", 4)
        sample_data_per_image = kwargs.get("sample_data_per_image", 8)
        self.image_dataset = ImageNetImageDataset(labels_cnt=labels_cnt, images_per_label=images_per_label)
        self.sample_dataset = SampleDataset(self.image_dataset, sample_data_per_image=sample_data_per_image)
        
        
    def run(self, force_run=False):
        sample_dataset = self.sample_dataset
        if force_run:
            attack_results_batch = self.attack_process.attack(sample_dataset)
        else:
            from EncoderAttack.attack.attack_result.attack_results import AttackResultsBatch
            attack_results_batch = AttackResultsBatch(self.attack_process, sample_dataset)
            try:
                attack_results_batch.load()
            except:
                attack_results_batch = self.attack_process.attack(sample_dataset)
        # self.visualizer.visualize(attack_results_batch)
        return attack_results_batch