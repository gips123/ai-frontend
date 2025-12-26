"""
Layout extraction module - Converts vision analysis to structured layout JSON
"""
import json
from typing import Dict, Any, List
from PIL import Image
from ..vision.base_model import VisionModelInterface
from .simple_extractor import SimpleLayoutExtractor
from .advanced_extractor import AdvancedLayoutExtractor


class LayoutExtractor:
    """
    Extracts structured layout from vision model analysis.
    Converts Vision → Structured Layout (JSON)
    """
    
    def __init__(self, vision_model: VisionModelInterface):
        """
        Initialize layout extractor with a vision model.
        
        Args:
            vision_model: Instance of VisionModelInterface
        """
        self.vision_model = vision_model
        self.simple_extractor = SimpleLayoutExtractor()
        self.advanced_extractor = AdvancedLayoutExtractor()
    
    def extract_layout(self, image_path: str) -> Dict[str, Any]:
        """
        Extract structured layout from image.
        
        Args:
            image_path: Path to the UI design image
            
        Returns:
            Structured layout dictionary in JSON format
        """
        # Load image
        image = Image.open(image_path)
        # Ensure RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image_width, image_height = image.size
        
        # Analyze image using vision model
        print("🔍 Analyzing image with trained model...")
        analysis = self.vision_model.analyze_image(image)
        
        # Check if model output is empty (model not trained or parsing failed)
        components = analysis.get("components", [])
        colors = analysis.get("colors", {})
        layout_data = analysis.get("layout", {})
        
        # Filter valid components (remove invalid positions)
        valid_components = []
        for comp in components:
            pos = comp.get("position", {})
            x = pos.get("x", 0)
            y = pos.get("y", 0)
            w = pos.get("width", 0)
            h = pos.get("height", 0)
            # Only keep valid components
            if x >= 0 and y >= 0 and w > 10 and h > 10:
                valid_components.append(comp)
        
        components = valid_components
        
        # If model output is empty or all invalid, use advanced extractor as fallback
        if not components and not colors and not layout_data:
            print("⚠️  Model output is empty or invalid, using advanced layout extractor...")
            print("   (Model needs more training data for better accuracy)")
            return self.advanced_extractor.extract_layout(image)
        
        if len(components) < len(valid_components):
            print(f"⚠️  Filtered {len(components) - len(valid_components)} invalid components")
        
        print(f"✅ Model analysis complete: {len(components)} valid components detected")
        
        # Extract structured layout from analysis
        layout = self._build_layout_structure(
            analysis=analysis,
            viewport_width=image_width,
            viewport_height=image_height
        )
        
        # If layout is still empty, use advanced extractor
        if not layout.get("sections") and not layout.get("components"):
            print("⚠️  Layout structure is empty, using advanced extractor...")
            return self.advanced_extractor.extract_layout(image)
        
        return layout
    
    def _build_layout_structure(
        self,
        analysis: Dict[str, Any],
        viewport_width: int,
        viewport_height: int
    ) -> Dict[str, Any]:
        """
        Build structured layout JSON from vision analysis.
        
        Args:
            analysis: Vision model analysis output
            viewport_width: Image width
            viewport_height: Image height
            
        Returns:
            Structured layout dictionary
        """
        # Parse description to extract components
        description = analysis.get("description", "")
        components = analysis.get("components", [])
        
        # Build layout structure
        layout = {
            "viewport": {
                "width": viewport_width,
                "height": viewport_height
            },
            "sections": self._extract_sections(description, components),
            "colorPalette": analysis.get("colors", {}),
            "typography": analysis.get("typography", {})
        }
        
        return layout
    
    def _extract_sections(
        self,
        description: str,
        components: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Extract sections from description and components.
        
        Uses components from model analysis to build sections.
        """
        sections = []
        
        # If we have layout data from model, use it
        # Otherwise, group components into sections
        
        if components:
            # Group components by position (simple heuristic)
            # Top 30% = header, rest = main
            header_components = []
            main_components = []
            
            for comp in components:
                pos = comp.get("position", {})
                y = pos.get("y", 0)
                # If component is in top 30% of screen, it's header
                if y < 324:  # Assuming 1080p, top 30% = 324px
                    header_components.append(comp)
                else:
                    main_components.append(comp)
            
            # Create header section if has components
            if header_components:
                sections.append({
                    "id": "header",
                    "type": "header",
                    "position": {
                        "x": 0,
                        "y": 0,
                        "width": 1920,
                        "height": 324
                    },
                    "background": {
                        "color": "#2F80ED"  # Default, bisa di-extract dari colors
                    },
                    "components": header_components
                })
            
            # Create main section
            if main_components:
                sections.append({
                    "id": "main-content",
                    "type": "main",
                    "position": {
                        "x": 0,
                        "y": 324,
                        "width": 1920,
                        "height": 756
                    },
                    "background": {
                        "color": "#FFFFFF"
                    },
                    "components": main_components
                })
        
        return sections
    
    def save_layout(self, layout: Dict[str, Any], output_path: str) -> None:
        """
        Save layout to JSON file.
        
        Args:
            layout: Layout dictionary
            output_path: Path to save JSON file
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(layout, f, indent=2, ensure_ascii=False)

