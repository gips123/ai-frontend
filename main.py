"""
Main entry point for Vision-to-Code AI system
"""
import sys
from pathlib import Path
from src.vision.custom_model import CustomVisionModel
from src.pipeline import VisionToCodePipeline
import config


def main():
    """Main function to run the pipeline"""
    
    # Initialize vision model
    print("🚀 Initializing Vision-to-Code AI System...")
    vision_model = CustomVisionModel()
    
    # Load model (replace with your model path)
    model_path = config.Config.VISION_MODEL_PATH
    device = config.Config.VISION_MODEL_DEVICE
    
    print(f"📦 Loading vision model from: {model_path}")
    vision_model.load_model(model_path, device)
    
    # Initialize pipeline
    pipeline = VisionToCodePipeline(vision_model)
    
    # Process image
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Default to foto-1.png if it exists
        default_image = Path("foto-1.png")
        if default_image.exists():
            image_path = str(default_image)
        else:
            print("❌ Error: Please provide an image path")
            print("Usage: python main.py <image_path>")
            sys.exit(1)
    
    # Run pipeline
    try:
        results = pipeline.process(image_path)
        print("\n✨ Pipeline completed successfully!")
        print(f"📄 HTML output: {results['html']}")
        if results['layout']:
            print(f"📋 Layout JSON: {results['layout']}")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

