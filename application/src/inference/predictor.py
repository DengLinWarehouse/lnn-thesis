# -*- coding: utf-8 -*-
"""
统一预测器

支持基础ResNet和LNN模型的推理。
"""

import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from typing import Tuple, List, Optional


def preprocess_image(image_path: str, size: int = 224) -> torch.Tensor:
    """预处理图片"""
    img = Image.open(image_path).convert('RGB')
    img = img.resize((size, size), Image.LANCZOS)
    img_array = np.array(img).astype('float32')
    img_array = img_array.transpose((2, 0, 1)) / 255.0
    return torch.from_numpy(img_array).unsqueeze(0)


def predict_single(model, image_path: str, device, label_dict: dict) -> Tuple[int, float, str]:
    """预测单张图片"""
    model.eval()
    input_tensor = preprocess_image(image_path).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    pred_class = predicted.item()
    pred_conf = confidence.item()
    pred_label = label_dict.get(str(pred_class), f"Class {pred_class}")
    
    return pred_class, pred_conf, pred_label


def predict_batch(model, folder_path: str, device, label_dict: dict) -> List[dict]:
    """批量预测"""
    results = []
    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    
    for filename in os.listdir(folder_path):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in valid_ext:
            continue
        
        image_path = os.path.join(folder_path, filename)
        try:
            pred_class, pred_conf, pred_label = predict_single(model, image_path, device, label_dict)
            results.append({
                'filename': filename,
                'predicted_class': pred_class,
                'predicted_label': pred_label,
                'confidence': pred_conf
            })
        except Exception as e:
            print(f"Warning: Error processing {filename}: {e}")
    
    return results


class Predictor:
    """预测器类"""
    
    def __init__(self, model, device='cuda', label_dict=None):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.label_dict = label_dict or {"0": "正常肺部", "1": "病毒性肺炎", "2": "新冠肺炎"}
    
    def predict(self, image_path: str) -> Tuple[int, float, str]:
        """预测单张图片"""
        return predict_single(self.model, image_path, self.device, self.label_dict)
    
    def predict_folder(self, folder_path: str) -> List[dict]:
        """批量预测"""
        return predict_batch(self.model, folder_path, self.device, self.label_dict)
    
    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, model_class, device='cuda', **model_kwargs):
        """从checkpoint加载"""
        model = model_class(**model_kwargs)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            model_dict = model.state_dict()
            filtered = {k: v for k, v in state_dict.items() 
                       if k in model_dict and v.shape == model_dict[k].shape}
            model_dict.update(filtered)
            model.load_state_dict(model_dict)
        
        return cls(model, device)

