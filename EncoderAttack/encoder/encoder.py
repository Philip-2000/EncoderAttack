import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
    
    def encode(self, image):
        raise AssertionError("encoder.encode is a virtual method, please implement it in the subclass")