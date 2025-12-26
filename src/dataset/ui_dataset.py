"""
Dataset class for UI design images and layout annotations
"""
import json
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import numpy as np


class UILayoutDataset(Dataset):
    """
    Dataset untuk training vision-to-layout model.
    
    Expected structure:
    data/
    ├── images/
    │   ├── image1.png
    │   ├── image2.png
    │   └── ...
    └── annotations/
        ├── image1.json
        ├── image2.json
        └── ...
    """
    
    def __init__(
        self,
        data_dir: str,
        image_size: Tuple[int, int] = (512, 512),
        augment: bool = False,
        split: str = "train"
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Root directory containing images/ and annotations/
            image_size: Target image size (height, width)
            augment: Whether to apply data augmentation
            split: Dataset split (train, val, test)
        """
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "images"
        self.annotation_dir = self.data_dir / "annotations"
        self.image_size = image_size
        self.split = split
        
        # Load image and annotation pairs
        self.samples = self._load_samples()
        
        # Setup transforms
        if augment and split == "train":
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def _load_samples(self) -> List[Tuple[str, str]]:
        """Load image-annotation pairs"""
        samples = []
        
        if not self.image_dir.exists():
            print(f"Warning: Image directory not found: {self.image_dir}")
            return samples
        
        if not self.annotation_dir.exists():
            print(f"Warning: Annotation directory not found: {self.annotation_dir}")
            return samples
        
        # Find all images
        image_files = list(self.image_dir.glob("*.png")) + list(self.image_dir.glob("*.jpg"))
        
        for img_path in image_files:
            ann_path = self.annotation_dir / f"{img_path.stem}.json"
            if ann_path.exists():
                samples.append((str(img_path), str(ann_path)))
            else:
                print(f"Warning: Annotation not found for {img_path.name}")
        
        print(f"Loaded {len(samples)} samples for {self.split} split")
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a sample.
        
        Returns:
            Dictionary with:
            - image: Tensor image
            - annotation: Annotation dictionary
            - components: Component tensor
            - colors: Color tensor
            - typography: Typography tensor
            - layout: Layout tensor
        """
        img_path, ann_path = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert("RGB")
        image_tensor = self.transform(image)
        
        # Load annotation
        with open(ann_path, 'r', encoding='utf-8') as f:
            annotation = json.load(f)
        
        # Extract targets
        components = self._extract_components(annotation)
        colors = self._extract_colors(annotation)
        typography = self._extract_typography(annotation)
        layout = self._extract_layout(annotation)
        
        return {
            "image": image_tensor,
            "components": components,
            "colors": colors,
            "typography": typography,
            "layout": layout,
            "image_path": img_path
        }
    
    def _extract_components(self, annotation: Dict) -> torch.Tensor:
        """Extract components as tensor (handles nested components)"""
        sections = annotation.get("sections", [])
        max_components = 50
        component_tensor = torch.zeros(max_components, 8)
        
        def extract_from_component(comp, comp_idx):
            """Recursively extract components"""
            if comp_idx >= max_components:
                return comp_idx
            
            pos = comp.get("position", {})
            styles = comp.get("styles", {})
            
            # Extract this component
            component_tensor[comp_idx] = torch.tensor([
                pos.get("x", 0) / 1920.0,  # Normalize
                pos.get("y", 0) / 1080.0,
                pos.get("width", 0) / 1920.0,
                pos.get("height", 0) / 1080.0,
                self._component_type_to_id(comp.get("type", "div")),
                1.0,  # Confidence
                self._color_to_id(styles.get("color", "#000000")),
                self._font_size_to_id(styles.get("fontSize", "text-base"))
            ])
            comp_idx += 1
            
            # Extract nested components
            for nested_comp in comp.get("components", []):
                if comp_idx >= max_components:
                    break
                comp_idx = extract_from_component(nested_comp, comp_idx)
            
            return comp_idx
        
        comp_idx = 0
        for section in sections:
            # Extract components from section
            for comp in section.get("components", []):
                if comp_idx >= max_components:
                    break
                comp_idx = extract_from_component(comp, comp_idx)
        
        return component_tensor
    
    def _extract_colors(self, annotation: Dict) -> torch.Tensor:
        """Extract colors as tensor"""
        color_palette = annotation.get("colorPalette", {})
        color_tensor = torch.zeros(20)  # 10 colors * 2 (RGB)
        
        colors_list = list(color_palette.values())[:10]
        for i, color_hex in enumerate(colors_list):
            if i >= 10:
                break
            rgb = self._hex_to_rgb(color_hex)
            color_tensor[i * 2] = rgb[0] / 255.0
            color_tensor[i * 2 + 1] = rgb[1] / 255.0
        
        return color_tensor
    
    def _extract_typography(self, annotation: Dict) -> torch.Tensor:
        """Extract typography as tensor"""
        typography = annotation.get("typography", {})
        typo_tensor = torch.zeros(10)
        
        # Extract font sizes and weights
        typo_items = list(typography.items())[:5]
        for i, (key, value) in enumerate(typo_items):
            if i >= 5:
                break
            size_id = self._font_size_to_id(value.get("size", "text-base"))
            weight_id = 1 if value.get("weight") == "bold" else 0
            typo_tensor[i * 2] = size_id
            typo_tensor[i * 2 + 1] = weight_id
        
        return typo_tensor
    
    def _extract_layout(self, annotation: Dict) -> torch.Tensor:
        """Extract layout structure as tensor"""
        sections = annotation.get("sections", [])
        layout_tensor = torch.zeros(256)
        
        # Encode layout structure
        for i, section in enumerate(sections[:10]):  # Max 10 sections
            pos = section.get("position", {})
            layout_tensor[i * 4] = pos.get("x", 0) / 1920.0
            layout_tensor[i * 4 + 1] = pos.get("y", 0) / 1080.0
            layout_tensor[i * 4 + 2] = pos.get("width", 0) / 1920.0
            layout_tensor[i * 4 + 3] = pos.get("height", 0) / 1080.0
        
        return layout_tensor
    
    def _component_type_to_id(self, comp_type: str) -> float:
        """Convert component type to ID"""
        type_map = {
            "button": 0.0,
            "input": 1.0,
            "text": 2.0,
            "card": 3.0,
            "image": 4.0,
            "icon": 5.0,
            "div": 6.0
        }
        return type_map.get(comp_type, 6.0)
    
    def _color_to_id(self, color_hex: str) -> float:
        """Convert color to ID (simplified)"""
        # Simple hash-based color ID
        try:
            rgb = self._hex_to_rgb(color_hex)
            return (rgb[0] + rgb[1] + rgb[2]) / 765.0  # Normalize to 0-1
        except:
            return 0.0
    
    def _font_size_to_id(self, font_size: str) -> float:
        """Convert font size to ID"""
        size_map = {
            "text-xs": 0.0,
            "text-sm": 1.0,
            "text-base": 2.0,
            "text-lg": 3.0,
            "text-xl": 4.0,
            "text-2xl": 5.0,
            "text-3xl": 6.0
        }
        return size_map.get(font_size, 2.0)
    
    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def custom_collate_fn(batch):
    """
    Custom collate function untuk handle string fields (image_path).
    """
    # Separate tensor fields and string fields
    tensor_fields = {}
    string_fields = {}
    
    # Get all keys from first item
    keys = batch[0].keys()
    
    for key in keys:
        if isinstance(batch[0][key], str):
            # String field - keep as list
            string_fields[key] = [item[key] for item in batch]
        else:
            # Tensor field - stack tensors
            tensor_fields[key] = torch.stack([item[key] for item in batch])
    
    # Combine
    result = {**tensor_fields, **string_fields}
    return result


def create_dataloader(
    data_dir: str,
    batch_size: int = 8,
    image_size: Tuple[int, int] = (512, 512),
    augment: bool = False,
    split: str = "train",
    num_workers: int = 4
) -> torch.utils.data.DataLoader:
    """
    Create dataloader for dataset.
    
    Args:
        data_dir: Data directory
        batch_size: Batch size
        image_size: Image size
        augment: Data augmentation
        split: Dataset split
        num_workers: Number of worker processes
        
    Returns:
        DataLoader
    """
    dataset = UILayoutDataset(
        data_dir=data_dir,
        image_size=image_size,
        augment=augment,
        split=split
    )
    
    # Disable pin_memory on MPS (Apple Silicon) as it's not supported
    import torch
    pin_memory = True
    try:
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            pin_memory = False
    except:
        pass  # If MPS check fails, use default
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=custom_collate_fn
    )
    
    return dataloader

