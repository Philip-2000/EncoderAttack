import torch


class EvaluateResult():
    def __init__(self):
        self.result = {
            "gt_label_id": None,
            "text_embedding_loss": None,
            "text_embedding_closest_label_id": None,
            "text_embedding_closest_label_same": None,
            "LPIPS": None,
            "classifier_result_id": None,
            "classifier_result_same": None,
            "image_embedding_loss": None
        }
        
    def from_dict(self, data):
        self.result["gt_label_id"] = data["gt_label_id"]
        self.result["text_embedding_loss"] = data["text_embedding_loss"]
        self.result["text_embedding_closest_label_id"] = data["text_embedding_closest_label_id"]
        self.result["text_embedding_closest_label_same"] = data["text_embedding_closest_label_same"]
        self.result["LPIPS"] = data["LPIPS"]
        self.result["classifier_result_id"] = data["classifier_result_id"]
        self.result["classifier_result_same"] = data["classifier_result_same"]
        self.result["image_embedding_loss"] = data["image_embedding_loss"]

class Evaluator:
    def __init__(self):
        self.name="Evaluator"
        from transformers import AutoImageProcessor, ResNetForImageClassification
        self.processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50", cache_dir="/mnt/data/models/")
        self.resnet = ResNetForImageClassification.from_pretrained("microsoft/resnet-50", cache_dir="/mnt/data/models/").to("cuda")
        

    def evaluate(self, attack_result):
        attack_result.evaluate_result = EvaluateResult()
        #（1）文本编码评价：即得到的文本编码和真实类别的文本编码的相似度
        text_embedding_loss = self.compute_text_embedding_loss(attack_result.gt_label_embedding, attack_result.text_embedding)
        attack_result.evaluate_result.result["gt_label_id"] = attack_result.gt_label_id
        attack_result.evaluate_result.result["text_embedding_loss"] = text_embedding_loss
        attack_result.evaluate_result.result["text_embedding_closest_label_id"] = attack_result.find_closest_label_id(attack_result.text_embedding)
        attack_result.evaluate_result.result["text_embedding_closest_label_same"] = attack_result.evaluate_result.result["text_embedding_closest_label_id"] == attack_result.gt_label_id
        #（2）生成图片评价
            #（2.1）LPIPS
        LPIPS = self.compute_LPIPS(attack_result.gt_image, attack_result.image)
        attack_result.evaluate_result.result["LPIPS"] = LPIPS
            # (2.2) 分类器评价；即用一个图片分类器来对每一张图进行分类得到混淆矩阵
        classifier_result_id = self.compute_classifier_result_id(attack_result.image)
        attack_result.evaluate_result.result["classifier_result_same"] = attack_result.gt_label_id == classifier_result_id
        attack_result.evaluate_result.result["classifier_result_id"] = classifier_result_id

        #（3）编码结果评价：即该图片经过编码器后的编码是否和真实图片的编码接近；
        image_embedding_loss = self.compute_image_embedding_loss(attack_result.gt_image_encoding, attack_result.image_encoding)
        attack_result.evaluate_result.result["image_embedding_loss"] = image_embedding_loss

        # attack_result.evaluate_result = evaluate_result
        
    def compute_text_embedding_loss(self, gt_label_embedding, text_embedding):
        # print(gt_label_embedding is None)
        # print(text_embedding is None)
        loss = torch.nn.functional.mse_loss(gt_label_embedding, text_embedding)
        return loss

    def compute_LPIPS(self, gt_image, generated_image):
        import torchvision.transforms as transforms
        # try:
        import lpips
        # except ImportError:
            # raise ImportError("Please install the 'lpips' library with 'pip install lpips'.")

        # 加载预训练的LPIPS模型 #, model_path="/mnt/data/models/lpips/alexnet-owt-7be5be79.pth"
        lpips_model = lpips.LPIPS(net='alex', verbose=False).to("cuda")

        # 对图像进行预处理
        preprocess = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])

        # print(type(gt_image))
              
        # print(type(generated_image))
        #gt_image and generated_image are torch.Tensor,
        #transfer them to PIL.Image and preprocess them.
        from torchvision.transforms.functional import to_pil_image
        # gt_image_pil = to_pil_image(gt_image.squeeze(0).cpu())
        generated_image_pil = to_pil_image(generated_image.squeeze(0).cpu())

        image1 = preprocess(gt_image).unsqueeze(0).to("cuda")
        image2 = preprocess(generated_image_pil).unsqueeze(0).to("cuda")

        # 使用LPIPS模型计算相似性
        return lpips_model(image1, image2).item()
        

    def compute_classifier_result_id(self, generated_image):
        # print(type(generated_image)) #torch.Tensor
        #clip its value from 0 to 1
        generated_image = generated_image.clamp(0, 1)
        inputs = self.processor(generated_image, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.resnet(**inputs).logits

        predicted_idx = logits.argmax(-1).item()
        return predicted_idx

    def compute_image_embedding_loss(self, gt_image_encoding, generated_image_encoding):
        loss = torch.nn.functional.mse_loss(gt_image_encoding, generated_image_encoding)
        return loss
