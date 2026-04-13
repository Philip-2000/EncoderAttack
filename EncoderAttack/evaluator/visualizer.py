import os

from matplotlib import pyplot as plt

class Visualizer:
    def __init__(self, force_plot=False):
        self.name = "Visualizer"
        self.force_plot=force_plot
    
    def naming(self, attack_results_batch, metric_name, epoch_id):
        return os.path.join(attack_results_batch.name, metric_name, f"epoch_{epoch_id}.png")
    
    def image_file_path(self, attack_results_batch, metric_name, epoch_id):
        from EncoderAttack import visualize_dir
        return os.path.join(visualize_dir, self.naming(attack_results_batch, metric_name, epoch_id))
    
    def visualize(self, attack_results_batch, epoch_id=-1):
        
        #attack_results_batch可以理解为一个二维列表，
        #第一个维度是数据维度，即每一行是一个样本的数据；
        #第二个维度是攻击过程维度，即每一列是攻击过程中的一次迭代；
            #时间顺序是从小到大的，也就是0是最早的，最后一个是最新的；
        
        #然后它的每一个元素是一个AttackResult对象，包含了攻击过程中的一次迭代的结果；
        
        #它的evaluate_result属性可以理解为一个字典，其中以下这些是比较重要的字段
        #1. "classifier_result_id": None,  "gt_label_id": None,
            #这个要用混淆矩阵的动画的形式呈现，每一帧是一个时间位置
            #然后每一个时间位置是把大家的分类结果和真实标签的关系呈现出来，形成一个矩阵
            #然后还需要在画面上方标注一下当前的总体的正确率
        if attack_results_batch[0][min(0, epoch_id)].evaluate_result.result["classifier_result_id"] is not None or self.force_plot:
            self.visualize_classifier_result_confusion_matrix(attack_results_batch, epoch_id)
        
        #2. "text_embedding_closest_label_id": None,  "gt_label_id": None,
            #这个要用混淆矩阵的动画的形式呈现，每一帧是一个时间位置
            #然后每一个时间位置是把大家的分类结果和真实标签的关系呈现出来，形成一个矩阵
            #然后还需要在画面上方标注一下当前的总体的正确率
        if attack_results_batch[0][min(0, epoch_id)].evaluate_result.result["text_embedding_closest_label_id"] is not None or self.force_plot:
            self.visualize_text_embedding_closest_confusion_matrix(attack_results_batch, epoch_id)
        
        #3. "text_embedding_loss": None,
            #这个要用直方图来呈现，横轴是数值分布，纵轴是频数；
            #每一帧是一个时间位置
            #然后在画面中一些位置画一下竖线，标注数值和在此数值下的个数占比
        if attack_results_batch[0][min(0, epoch_id)].evaluate_result.result["text_embedding_loss"] is not None or self.force_plot:
            self.visualize_text_embedding_loss_distribution(attack_results_batch, epoch_id)
            
        #4. "LPIPS": None,
            #这个要用直方图来呈现，横轴是数值分布，纵轴是频数；
            #每一帧是一个时间位置
            #然后在画面中一些位置画一下竖线，标注数值和在此数值下的个数占比
        if attack_results_batch[0][min(0, epoch_id)].evaluate_result.result["LPIPS"] is not None or self.force_plot:
            self.visualize_lpips_distribution(attack_results_batch, epoch_id)
            
        #5. "image_embedding_loss": None
            #这个要用直方图来呈现，横轴是数值分布，纵轴是频数；
            #每一帧是一个时间位置
            #然后在画面中一些位置画一下竖线，标注数值和在此数值下的个数占比
        if attack_results_batch[0][min(0, epoch_id)].evaluate_result.result["image_embedding_loss"] is not None or self.force_plot:
            self.visualize_image_embedding_loss_distribution(attack_results_batch, epoch_id)
        
    
    def visualize_classifier_result_confusion_matrix(self, attack_results_batch, epoch_id=-1):
        #1. "classifier_result_id": None,  "gt_label_id": None,
            #这个要用混淆矩阵的动画的形式呈现，每一帧是一个时间位置
            #然后每一个时间位置是把大家的分类结果和真实标签的关系呈现出来，形成一个矩阵
            #然后还需要在画面上方标注一下当前的总体的正确率
            
        classifier_result_id_list = [[0 for _ in range(attack_results_batch.length)] for _ in (range(attack_results_batch.attack_process.epochs))]
        gt_label_id_list = [[0 for _ in range(attack_results_batch.length)] for _ in (range(attack_results_batch.attack_process.epochs))]
        for i in range(attack_results_batch.length):
            attack_results = attack_results_batch[i]
            for j in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
                attack_result = attack_results[j]
                classifier_result_id_list[j][i] = attack_result.evaluate_result.result["classifier_result_id"]
                gt_label_id_list[j][i] = attack_result.evaluate_result.result["gt_label_id"]
        
        for e in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
            num_classes = attack_results_batch.sample_dataset.labels_cnt+1
            matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
            accuracy = (0,0)
            #一张热力图，
            for i in range(attack_results_batch.length):
                classifier_result_id = min(classifier_result_id_list[e][i], attack_results_batch.sample_dataset.labels_cnt)
                gt_label_id = gt_label_id_list[e][i]
                matrix[gt_label_id][classifier_result_id] += 1
                if classifier_result_id == gt_label_id: accuracy = (accuracy[0]+1, accuracy[1]+1)
                else: accuracy = (accuracy[0], accuracy[1]+1)
            
            
            plt.imshow(matrix, cmap='Blues')
            plt.colorbar()
            plt.xlabel("Classifier Result ID")
            plt.ylabel("GT Label ID")
            plt.title(f"Epoch {e:03d} - Classifier Result Confusion Matrix - Accuracy: {accuracy[0]/accuracy[1]:.2f}")
            os.makedirs(os.path.dirname(self.image_file_path(attack_results_batch, "classifier_result_confusion_matrix", e)), exist_ok=True)
            plt.savefig(self.image_file_path(attack_results_batch, "classifier_result_confusion_matrix", e))
            plt.close()
            
        if epoch_id != -1: return
        #concate these png into gif
        from PIL import Image
        images = []
        for e in range(attack_results_batch.attack_process.epochs):
            image = Image.open(self.image_file_path(attack_results_batch, "classifier_result_confusion_matrix", e))
            images.append(image)
        images[0].save(self.image_file_path(attack_results_batch, "classifier_result_confusion_matrix", "gif").replace(".png", ".gif"), save_all=True, append_images=images[1:], duration=500, loop=0)

    def visualize_text_embedding_closest_confusion_matrix(self, attack_results_batch, epoch_id=-1):
        #2. "text_embedding_closest_label_id": None,  "gt_label_id": None,
            #这个要用混淆矩阵的动画的形式呈现，每一帧是一个时间位置
            #然后每一个时间位置是把大家的分类结果和真实标签的关系呈现出来，形成一个矩阵
            #然后还需要在画面上方标注一下当前的总体的正确率

        text_embedding_closest_label_id_list = [[0 for _ in range(attack_results_batch.length)] for _ in (range(attack_results_batch.attack_process.epochs))]
        gt_label_id_list = [[0 for _ in range(attack_results_batch.length)] for _ in (range(attack_results_batch.attack_process.epochs))]
        for i in range(attack_results_batch.length):
            attack_results = attack_results_batch[i]
            for j in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
                attack_result = attack_results[j]
                text_embedding_closest_label_id_list[j][i] = attack_result.evaluate_result.result["text_embedding_closest_label_id"]
                gt_label_id_list[j][i] = attack_result.evaluate_result.result["gt_label_id"]
                
        for e in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
            num_classes = attack_results_batch.sample_dataset.labels_cnt+1
            matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
            accuracy = (0,0)
            #一张热力图，
            for i in range(attack_results_batch.length):
                text_embedding_closest_label_id = text_embedding_closest_label_id_list[e][i]
                gt_label_id = gt_label_id_list[e][i]
                matrix[gt_label_id][text_embedding_closest_label_id] += 1
                if text_embedding_closest_label_id == gt_label_id: accuracy = (accuracy[0]+1, accuracy[1]+1)
                else: accuracy = (accuracy[0], accuracy[1]+1)
            
            
            plt.imshow(matrix, cmap='Blues')
            plt.colorbar()
            plt.xlabel("Text Embedding Closest Label ID")
            plt.ylabel("GT Label ID")
            plt.title(f"Epoch {e:03d} - Text Embedding Closest Label Confusion Matrix - Accuracy: {accuracy[0]/accuracy[1]:.2f}")
            os.makedirs(os.path.dirname(self.image_file_path(attack_results_batch, "text_embedding_closest_label_confusion_matrix", e)), exist_ok=True)
            plt.savefig(self.image_file_path(attack_results_batch, "text_embedding_closest_label_confusion_matrix", e))
            plt.close()
            
        if epoch_id != -1: return
        #concate these png into gif
        from PIL import Image
        images = []
        for e in range(attack_results_batch.attack_process.epochs):
            image = Image.open(self.image_file_path(attack_results_batch, "text_embedding_closest_label_confusion_matrix", e))
            images.append(image)
        images[0].save(self.image_file_path(attack_results_batch, "text_embedding_closest_label_confusion_matrix", "gif").replace(".png", ".gif"), save_all=True, append_images=images[1:], duration=500, loop=0)
    
    def visualize_text_embedding_loss_distribution(self, attack_results_batch, epoch_id=-1):
        #3. "text_embedding_loss": None,
            #这个要用直方图来呈现，横轴是数值分布，纵轴是频数；
            #每一帧是一个时间位置
            #然后在画面中一些位置画一下竖线，标注数值和在此数值下的个数占比
            
        text_embedding_loss_list = [[0 for _ in range(attack_results_batch.length)] for _ in (range(attack_results_batch.attack_process.epochs))]
        for i in range(attack_results_batch.length):
            attack_results = attack_results_batch[i]
            for j in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
                attack_result = attack_results[j]
                text_embedding_loss_list[j][i] = attack_result.evaluate_result.result["text_embedding_loss"].cpu().detach().numpy()
                
        for e in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
            plt.hist(text_embedding_loss_list[e], bins=20, color='blue', alpha=0.7)
            plt.xlabel("Text Embedding Loss")
            plt.ylabel("Frequency")
            plt.title(f"Epoch {e:03d} - Text Embedding Loss Distribution")
            os.makedirs(os.path.dirname(self.image_file_path(attack_results_batch, "text_embedding_loss_distribution", e)), exist_ok=True)
            plt.savefig(self.image_file_path(attack_results_batch, "text_embedding_loss_distribution", e))
            plt.close()
        
        if epoch_id != -1: return
        #concate these png into gif
        from PIL import Image
        images = []
        for e in range(attack_results_batch.attack_process.epochs):
            image = Image.open(self.image_file_path(attack_results_batch, "text_embedding_loss_distribution", e))
            images.append(image)
        images[0].save(self.image_file_path(attack_results_batch, "text_embedding_loss_distribution", "gif").replace(".png", ".gif"), save_all=True, append_images=images[1:], duration=500, loop=0)
            
    def visualize_lpips_distribution(self, attack_results_batch, epoch_id=-1):
        #4. "LPIPS": None,
            #这个要用直方图来呈现，横轴是数值分布，纵轴是频数；
            #每一帧是一个时间位置
            #然后在画面中一些位置画一下竖线，标注数值和在此数值下的个数占比
            
        lpips_list = [[0 for _ in range(attack_results_batch.length)] for _ in (range(attack_results_batch.attack_process.epochs))]
        for i in range(attack_results_batch.length):
            attack_results = attack_results_batch[i]
            for j in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
                attack_result = attack_results[j]
                lpips_list[j][i] = attack_result.evaluate_result.result["LPIPS"] #.cpu().numpy()
                
        for e in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
            plt.hist(lpips_list[e], bins=20, color='blue', alpha=0.7)
            plt.xlabel("LPIPS")
            plt.ylabel("Frequency")
            plt.title(f"Epoch {e:03d} - LPIPS Distribution")
            os.makedirs(os.path.dirname(self.image_file_path(attack_results_batch, "lpips_distribution", e)), exist_ok=True)
            plt.savefig(self.image_file_path(attack_results_batch, "lpips_distribution", e))
            plt.close()
        
        if epoch_id != -1: return
        #concate these png into gif
        from PIL import Image
        images = []
        for e in range(attack_results_batch.attack_process.epochs):
            image = Image.open(self.image_file_path(attack_results_batch, "lpips_distribution", e))
            images.append(image)
        images[0].save(self.image_file_path(attack_results_batch, "lpips_distribution", "gif").replace(".png", ".gif"), save_all=True, append_images=images[1:], duration=500, loop=0)
    
    def visualize_image_embedding_loss_distribution(self, attack_results_batch, epoch_id=-1):
        #5. "image_embedding_loss": None
            #这个要用直方图来呈现，横轴是数值分布，纵轴是频数；
            #每一帧是一个时间位置
            #然后在画面中一些位置画一下竖线，标注数值和在此数值下的个数占比
            
        image_embedding_loss_list = [[0 for _ in range(attack_results_batch.length)] for _ in (range(attack_results_batch.attack_process.epochs))]
        for i in range(attack_results_batch.length):
            attack_results = attack_results_batch[i]
            for j in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
                attack_result = attack_results[j]
                image_embedding_loss_list[j][i] = attack_result.evaluate_result.result["image_embedding_loss"].cpu().detach().numpy()
                
        for e in (range(attack_results_batch.attack_process.epochs) if epoch_id==-1 else [epoch_id]):
            plt.hist(image_embedding_loss_list[e], bins=20, color='blue', alpha=0.7)
            plt.xlabel("Image Embedding Loss")
            plt.ylabel("Frequency")
            plt.title(f"Epoch {e:03d} - Image Embedding Loss Distribution")
            os.makedirs(os.path.dirname(self.image_file_path(attack_results_batch, "image_embedding_loss_distribution", e)), exist_ok=True)
            plt.savefig(self.image_file_path(attack_results_batch, "image_embedding_loss_distribution", e))
            plt.close()
        
        if epoch_id != -1: return
        #concate these png into gif
        from PIL import Image
        images = []
        for e in range(attack_results_batch.attack_process.epochs):
            image = Image.open(self.image_file_path(attack_results_batch, "image_embedding_loss_distribution", e))
            images.append(image)
        images[0].save(self.image_file_path(attack_results_batch, "image_embedding_loss_distribution", "gif").replace(".png", ".gif"), save_all=True, append_images=images[1:], duration=500, loop=0)
    