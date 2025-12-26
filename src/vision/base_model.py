"""
Base interface for custom vision models
"""
from abc import ABC, abstractmethod
from typing import Dict, Any
from PIL import Image


class VisionModelInterface(ABC):
    """
    Abstract base class for vision models.
    Implement this class to integrate your custom vision model.
    """
    
    @abstractmethod
    def load_model(self, model_path: str, device: str = "cpu") -> None:
        """
        Load the vision model from the specified path.
        
        Args:
            model_path: Path to the model file or directory
            device: Device to run the model on ('cpu', 'cuda', etc.)
        """
        pass
    
    @abstractmethod
    def analyze_image(self, image: Image.Image) -> Dict[str, Any]:
        """
        Analyze an image and return structured description.
        
        Args:
            image: PIL Image object
            
        Returns:
            Dictionary containing:
            - description: Detailed text description of the image
            - components: List of detected UI components
            - layout: Layout structure information
            - colors: Detected color palette
            - typography: Typography information
        """
        pass
    
    @abstractmethod
    def get_image_description(self, image: Image.Image) -> str:
        """
        Get a detailed text description of the image.
        
        Args:
            image: PIL Image object
            
        Returns:
            Detailed text description
        """
        pass
    
    def preprocess_image(self, image: Image.Image) -> Image.Image:
        """
        Preprocess image before analysis (optional override).
        
        Args:
            image: PIL Image object
            
        Returns:
            Preprocessed PIL Image
        """
        return image

