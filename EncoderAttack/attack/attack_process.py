import torch
from tqdm import tqdm

class AttackProcess():
    def __init__(self, encoder, generator, evaluator, epochs=100, initial_rate=4, batch_size=64, **kwargs):
        self.encoder = encoder
        self.generator = generator
        self.evaluator = evaluator
        self.epochs = epochs
        self.initial_rate = initial_rate
        self.batch_size = batch_size
        
    def forward(self, sample_dataset_slice, generate_image=True, encode_image=True):
        return self.generator.forward(sample_dataset_slice, self.encoder, generate_image, encode_image)
        start_latents = torch.cat([sample_data.start_latent for sample_data in sample_dataset_slice], dim=0)
        prompt_embeds = torch.cat([sample_data.prompt_embed for sample_data in sample_dataset_slice], dim=0)
        if generate_image:
            images = self.generator.generate(start_latents, prompt_embeds)
        # print("type(images):", type(images), "images.shape:", images.shape, "images.dtype:", images.dtype, "images.min():", images.min().item(), "images.max():", images.max().item())
        if encode_image:
            image_encodings = self.encoder.encode(images, dim_order="BCHW", data_range=(0, 1))
        return images, image_encodings, prompt_embeds, start_latents
        

    def attack(self, sample_dataset):
        
        #(0) 真实值筹备
            #(0.1) 图片加载，类别加载；即ImageNetImageDataset的功能
            #(0.2) 真实值特征提取；即encoder.encode_pil_image的功能
            #(0.3) 类别的文本编码准备好
        sample_dataset.encode_image(self.encoder)
        if hasattr(self.generator, 'encode_prompt'):
            sample_dataset.embed_text( self.generator.encode_prompt ) #(self.generator.text_embedder, self.generator.tokenizer))
        

        from . import AttackResultsBatch
        attack_results_batch = AttackResultsBatch(self, sample_dataset)
        
        #(1) 初始化
            #(1.1) 生成（sample_per_image*initial_rate）个初始随机噪声，生成初始随机文本编码
                #sample_per_image是8，initial_rate我觉得取4就行
            #(1.2) 分别生成图片，再编码图片，和真实图片的编码进行对比
            #(1.3) 从中挑选出sample_per_image套最接近的噪声和文本编码，作为初始；
        
        sample_dataset.initialize_noise(self)
        print("Initialization done.")
        
        #(2) 降噪循环
        for epoch_id in range(self.epochs):
            for batch_start_id in tqdm(range(0, len(attack_results_batch), self.batch_size)):
                #(2.1) 前向传播
                images, image_encodings, text_embeddings, noises = self.forward(
                    sample_dataset_slice=sample_dataset[batch_start_id:batch_start_id+self.batch_size]
                )
                
                for i in range(self.batch_size):
                    attack_results_batch[batch_start_id+i][epoch_id].update(images[i], image_encodings[i], text_embeddings[i] if text_embeddings is not None else None, noises[i])
                   
                #(2.2) 计算损失 且 评价结果
                for i in range(self.batch_size):
                    self.evaluator.evaluate(attack_results_batch[batch_start_id+i][epoch_id], sample_dataset)
                
                #(2.3) 反向传播
                loss = torch.stack([attack_results_batch[batch_start_id+i][epoch_id].evaluate_result.result["image_embedding_loss"] for i in range(self.batch_size)]).mean()
                
                sample_dataset.update(loss)
            
            print(f"Epoch {epoch_id}/{self.epochs} done.")
                
        return attack_results_batch
