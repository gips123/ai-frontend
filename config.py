"""
Configuration module for Vision-to-Code AI system
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Application configuration"""
    
    # Vision Model Settings
    VISION_MODEL_TYPE = os.getenv("VISION_MODEL_TYPE", "custom")
    # Auto-detect trained model if exists, otherwise use default
    _default_model = "./checkpoints/final_model.pt" if Path("./checkpoints/final_model.pt").exists() else "./models/vision_model"
    VISION_MODEL_PATH = os.getenv("VISION_MODEL_PATH", _default_model)
    VISION_MODEL_DEVICE = os.getenv("VISION_MODEL_DEVICE", "cpu")
    
    # Layout Extraction Settings
    LAYOUT_EXTRACTION_MODE = os.getenv("LAYOUT_EXTRACTION_MODE", "structured")
    OUTPUT_FORMAT = os.getenv("OUTPUT_FORMAT", "json")
    
    # Code Generation Settings
    CODE_GENERATION_FRAMEWORK = os.getenv("CODE_GENERATION_FRAMEWORK", "tailwind")
    CODE_OUTPUT_DIR = os.getenv("CODE_OUTPUT_DIR", "./output")
    
    # Project Paths
    BASE_DIR = Path(__file__).parent
    MODELS_DIR = BASE_DIR / "models"
    OUTPUT_DIR = BASE_DIR / "output"
    TEMP_DIR = BASE_DIR / "temp"
    
    @classmethod
    def ensure_directories(cls):
        """Create necessary directories if they don't exist"""
        cls.MODELS_DIR.mkdir(exist_ok=True)
        cls.OUTPUT_DIR.mkdir(exist_ok=True)
        cls.TEMP_DIR.mkdir(exist_ok=True)

