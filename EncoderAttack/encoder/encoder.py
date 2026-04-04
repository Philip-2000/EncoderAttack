import torch.nn as nn
import torch
import PIL
import PIL.Image
import numpy as np

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
    
    def encode(self, image):
        raise AssertionError("encoder.encode is a virtual method, please implement it in the subclass")
    
    def unify_format(self,
               image : torch.Tensor | list[torch.Tensor] | list[PIL.Image.Image] | PIL.Image.Image,
               dim_order : str,
               data_range : tuple,
               ) -> torch.Tensor:
        if isinstance(image, torch.Tensor) and image.dim() == 3:
            image_data_torch = torch.stack([image], dim=0).to(self.device) if image.dim() == 3 else image.to(self.device)
            assert dim_order in ["CHW", "HWC"], "Unsupported dim_order: {}".format(dim_order)
            dim_order = f"B{dim_order}"
        elif isinstance(image, torch.Tensor) and image.dim() == 4:
            image_data_torch = image.to(self.device)
            assert dim_order in ["BCHW", "BHWC"], "Unsupported dim_order: {}".format(dim_order)
        elif isinstance(image, list) and all(isinstance(img, torch.Tensor) for img in image):
            image_data_torch = torch.stack(image, dim=0).to(self.device)
        elif isinstance(image, PIL.Image.Image):
            image_data_torch = torch.stack([torch.from_numpy(np.array(image)).float()], dim=0).to(self.device)
            dim_order = "BCHW"
            data_range = (0.0, 255.0)
        elif isinstance(image, list) and all(isinstance(img, PIL.Image.Image) for img in image):
            image_data_torch =  torch.stack([torch.from_numpy(np.array(img)).float() for img in image], dim=0).to(self.device)
            dim_order = "BCHW"
            data_range = (0.0, 255.0)
        else:
            raise ValueError("Unsupported image type: {}".format(type(image)))

        return image_data_torch, dim_order, data_range
    
    def unify_dim_range(self, image_data_torch : torch.Tensor, dim_order : str, data_range : tuple, target_dim_order : str = "BCHW", target_data_range : tuple = (0.0, 1.0) ) -> torch.Tensor:
        if dim_order == "BCHW":
            if target_dim_order == "BCHW":
                pass
            elif target_dim_order == "BHWC":
                image_data_torch = image_data_torch.permute(0, 2, 3, 1)
            else:
                raise ValueError("Unsupported target_dim_order: {}".format(target_dim_order))
        elif dim_order == "BHWC":
            if target_dim_order == "BHWC":
                pass
            elif target_dim_order == "BCHW":
                image_data_torch = image_data_torch.permute(0, 3, 1, 2)
            else:
                raise ValueError("Unsupported target_dim_order: {}".format(target_dim_order))
        else:
            raise ValueError("Unsupported dim_order: {}".format(dim_order))
        
        if data_range == (0.0, 255.0):
            image_data_torch = image_data_torch / 255.0
        elif data_range == (0.0, 1.0):
            pass
        elif data_range == (-1.0, 1.0):
            image_data_torch = (image_data_torch + 1.0) / 2.0
        else:
            raise ValueError("Unsupported data_range: {}".format(data_range))
        
        #data_range currently is (0.0, 1.0), then to target_data_range
        if target_data_range == (0.0, 255.0):
            image_data_torch = image_data_torch * 255.0
        elif target_data_range == (0.0, 1.0):
            pass
        elif target_data_range == (-1.0, 1.0):
            image_data_torch = image_data_torch * 2.0 - 1.01
        else:
            raise ValueError("Unsupported target_data_range: {}".format(target_data_range))
        
        return image_data_torch.to(self.device)