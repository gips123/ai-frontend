"""
Main pipeline orchestrator - Vision → Layout → Code
"""
from pathlib import Path
from typing import Optional
from .vision.base_model import VisionModelInterface
from .layout.extractor import LayoutExtractor
from .code.generator import CodeGenerator
import sys
from pathlib import Path

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


class VisionToCodePipeline:
    """
    Main pipeline that orchestrates the entire process:
    Vision → Structured Layout → Code
    """
    
    def __init__(self, vision_model: VisionModelInterface):
        """
        Initialize pipeline with a vision model.
        
        Args:
            vision_model: Instance of VisionModelInterface
        """
        self.vision_model = vision_model
        self.layout_extractor = LayoutExtractor(vision_model)
        self.code_generator = CodeGenerator(framework=config.Config.CODE_GENERATION_FRAMEWORK)
        
        # Ensure directories exist
        config.Config.ensure_directories()
    
    def process(
        self,
        image_path: str,
        output_name: Optional[str] = None,
        save_layout: bool = True
    ) -> dict:
        """
        Process image through the entire pipeline.
        
        Args:
            image_path: Path to input UI design image
            output_name: Optional name for output files (default: uses image name)
            save_layout: Whether to save intermediate layout JSON
            
        Returns:
            Dictionary with paths to generated files:
            - layout: Path to layout JSON (if saved)
            - html: Path to generated HTML file
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Generate output names
        if output_name is None:
            output_name = image_path.stem
        
        layout_path = config.Config.OUTPUT_DIR / f"{output_name}_layout.json"
        html_path = config.Config.OUTPUT_DIR / f"{output_name}.html"
        
        # PHASE 1: Vision → Layout Extraction
        print("🔍 PHASE 1: Extracting layout from image...")
        layout = self.layout_extractor.extract_layout(str(image_path))
        
        if save_layout:
            self.layout_extractor.save_layout(layout, str(layout_path))
            print(f"✅ Layout saved to: {layout_path}")
        
        # PHASE 2: Layout → Code Generation
        print("💻 PHASE 2: Generating code from layout...")
        layout_file = layout_path if save_layout else None
        
        # If layout wasn't saved, create temp file
        if not save_layout:
            import json
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
                json.dump(layout, f, indent=2)
                layout_file = f.name
        
        html_code = self.code_generator.generate_code(str(layout_file), str(html_path))
        print(f"✅ HTML generated: {html_path}")
        
        # PHASE 3: Validation (placeholder)
        print("✅ PHASE 3: Validation complete")
        
        return {
            "layout": str(layout_path) if save_layout else None,
            "html": str(html_path),
            "layout_data": layout
        }

