"""
Trained Vision Model Implementation
Uses the trained VisionToLayoutModel for inference
"""
from typing import Dict, Any
from PIL import Image
import torch
import torchvision.transforms as transforms
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.vision_model import VisionToLayoutModel, create_model
from .base_model import VisionModelInterface


class CustomVisionModel(VisionModelInterface):
    """
    Custom vision model implementation using trained VisionToLayoutModel.
    """
    
    def __init__(self):
        self.model = None
        self.device = "cpu"
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self, model_path: str, device: str = "cpu") -> None:
        """
        Load trained vision model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint (.pt file)
            device: Device to load on (cpu/cuda)
        """
        import torch
        
        self.device = device
        
        print(f"Loading trained model from {model_path} on device {device}")
        
        # Create model architecture (must match training config)
        self.model = create_model(
            backbone="resnet50",
            hidden_size=512,
            pretrained=False
        )
        
        # Load checkpoint
        try:
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            checkpoint = torch.load(model_path, map_location=device)
            
            # Handle different checkpoint formats
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                # Assume it's a direct state dict
                self.model.load_state_dict(checkpoint)
            
            self.model.to(device)
            self.model.eval()
            print("✅ Model loaded successfully")
            
        except FileNotFoundError:
            print(f"⚠️  Model file not found: {model_path}")
            print("⚠️  Using untrained model (random weights)")
            self.model.to(device)
            self.model.eval()
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("⚠️  Using untrained model (random weights)")
            self.model.to(device)
            self.model.eval()
    
    def analyze_image(self, image: Image.Image) -> Dict[str, Any]:
        """
        Analyze image using trained model.
        
        Args:
            image: PIL Image object
            
        Returns:
            Dictionary with analysis results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Preprocess image - ensure RGB format
        processed_image = self.preprocess_image(image)
        if processed_image.mode != 'RGB':
            processed_image = processed_image.convert('RGB')
        
        # Convert to tensor
        image_tensor = self.transform(processed_image).unsqueeze(0).to(self.device)
        
        # Run inference
        with torch.no_grad():
            prediction = self.model.predict_layout(image_tensor)
        
        # Generate description
        description = self.get_image_description(processed_image)
        
        # Format output
        return {
            "description": description,
            "components": prediction.get("components", []),
            "layout": prediction.get("layout", {}),
            "colors": prediction.get("colors", {}),
            "typography": prediction.get("typography", {})
        }
    
    def get_image_description(self, image: Image.Image) -> str:
        """
        Get detailed description from model.
        
        Args:
            image: PIL Image object
            
        Returns:
            Description text
        """
        if self.model is None:
            return "Model not loaded"
        
        # Ensure RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to tensor
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Generate description (if model supports it)
        try:
            description = self.model.generate_description(image_tensor)
            return description
        except:
            # Fallback: generate basic description from components
            with torch.no_grad():
                prediction = self.model.predict_layout(image_tensor)
            
            components = prediction.get("components", [])
            num_components = len(components)
            
            return f"UI design with {num_components} detected components. Layout structure extracted from image."
    
    def _parse_model_output(self, model_output: Any) -> Dict[str, Any]:
        """
        Parse model output into structured format.
        
        Args:
            model_output: Raw model output
            
        Returns:
            Parsed output dictionary
        """
        # Model already returns structured format from predict_layout
        if isinstance(model_output, dict):
            return model_output
        
        return {}
