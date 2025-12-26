"""
Evaluation utilities for trained model
"""
import torch
import json
from pathlib import Path
from typing import Dict, Any, List
from PIL import Image
import torchvision.transforms as transforms
import numpy as np

from ..models.vision_model import VisionToLayoutModel


class ModelEvaluator:
    """
    Evaluator for trained vision-to-layout model.
    """
    
    def __init__(self, model: VisionToLayoutModel, device: str = "cpu"):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model
            device: Device to run on
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def evaluate_image(self, image_path: str) -> Dict[str, Any]:
        """
        Evaluate single image.
        
        Args:
            image_path: Path to image
            
        Returns:
            Predicted layout structure
        """
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            prediction = self.model.predict_layout(image_tensor)
        
        return prediction
    
    def evaluate_batch(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Evaluate batch of images.
        
        Args:
            image_paths: List of image paths
            
        Returns:
            List of predictions
        """
        # Load images
        images = []
        for path in image_paths:
            image = Image.open(path).convert("RGB")
            image_tensor = self.transform(image)
            images.append(image_tensor)
        
        # Batch
        batch = torch.stack(images).to(self.device)
        
        # Predict
        with torch.no_grad():
            predictions = self.model.predict_layout(batch)
        
        return predictions
    
    def compare_with_ground_truth(
        self,
        prediction: Dict[str, Any],
        ground_truth: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Compare prediction with ground truth.
        
        Args:
            prediction: Model prediction
            ground_truth: Ground truth annotation
            
        Returns:
            Dictionary with metrics
        """
        metrics = {}
        
        # Component detection accuracy
        pred_components = len(prediction.get("components", []))
        gt_components = len(ground_truth.get("sections", []))
        for section in ground_truth.get("sections", []):
            gt_components += len(section.get("components", []))
        
        metrics["component_count_diff"] = abs(pred_components - gt_components)
        metrics["component_count_ratio"] = pred_components / max(gt_components, 1)
        
        # Color accuracy (simplified)
        pred_colors = set(prediction.get("colors", {}).values())
        gt_colors = set(ground_truth.get("colorPalette", {}).values())
        if gt_colors:
            color_intersection = len(pred_colors.intersection(gt_colors))
            metrics["color_accuracy"] = color_intersection / len(gt_colors)
        else:
            metrics["color_accuracy"] = 0.0
        
        return metrics
    
    def save_prediction(self, prediction: Dict[str, Any], output_path: str):
        """Save prediction to JSON file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(prediction, f, indent=2, ensure_ascii=False)


def load_trained_model(checkpoint_path: str, device: str = "cpu") -> VisionToLayoutModel:
    """
    Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load on
        
    Returns:
        Loaded model
    """
    from ..models.vision_model import create_model
    
    # Create model (use same config as training)
    model = create_model(backbone="resnet50", hidden_size=512, pretrained=False)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    return model

