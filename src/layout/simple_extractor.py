"""
Simple layout extractor untuk fallback ketika model belum dilatih
Menggunakan basic image analysis untuk extract layout structure
"""
from PIL import Image, ImageStat
from typing import Dict, Any, List, Tuple
import numpy as np
from collections import Counter


class SimpleLayoutExtractor:
    """
    Simple extractor yang menggunakan basic image analysis
    untuk extract layout ketika model belum dilatih
    """
    
    def extract_basic_layout(self, image: Image.Image) -> Dict[str, Any]:
        """
        Extract basic layout dari gambar menggunakan simple heuristics.
        
        Args:
            image: PIL Image object
            
        Returns:
            Basic layout structure
        """
        width, height = image.size
        
        # Extract colors
        colors = self._extract_colors(image)
        
        # Detect sections (simple: top 30% = header, bottom 70% = main)
        sections = self._detect_sections(image, width, height)
        
        # Extract typography info (basic)
        typography = self._extract_basic_typography()
        
        return {
            "viewport": {
                "width": width,
                "height": height
            },
            "sections": sections,
            "colorPalette": colors,
            "typography": typography
        }
    
    def _extract_colors(self, image: Image.Image) -> Dict[str, str]:
        """Extract dominant colors dari gambar"""
        # Resize untuk speed
        small_image = image.resize((100, 100))
        
        # Get pixels
        pixels = np.array(small_image)
        pixels = pixels.reshape(-1, 3)
        
        # Get dominant colors
        colors_list = []
        for pixel in pixels[::10]:  # Sample every 10th pixel
            hex_color = f"#{pixel[0]:02x}{pixel[1]:02x}{pixel[2]:02x}"
            colors_list.append(hex_color)
        
        # Get most common colors
        color_counts = Counter(colors_list)
        dominant_colors = [color for color, _ in color_counts.most_common(6)]
        
        # Create color palette
        palette = {}
        color_names = ["primary", "secondary", "accent", "background", "text", "border"]
        for i, color in enumerate(dominant_colors[:len(color_names)]):
            palette[color_names[i]] = color
        
        return palette
    
    def _detect_sections(self, image: Image.Image, width: int, height: int) -> List[Dict[str, Any]]:
        """Detect basic sections dari gambar"""
        sections = []
        
        # Simple heuristic: analyze top and bottom regions
        top_region = image.crop((0, 0, width, int(height * 0.3)))
        main_region = image.crop((0, int(height * 0.3), width, height))
        
        # Get average colors
        top_color = self._get_dominant_color(top_region)
        main_color = self._get_dominant_color(main_region)
        
        # Create header section if top region is different
        if top_color != main_color:
            sections.append({
                "id": "header",
                "type": "header",
                "position": {
                    "x": 0,
                    "y": 0,
                    "width": width,
                    "height": int(height * 0.3)
                },
                "background": {
                    "color": top_color
                },
                "components": []
            })
        
        # Main content section
        sections.append({
            "id": "main-content",
            "type": "main",
            "position": {
                "x": 0,
                "y": int(height * 0.3),
                "width": width,
                "height": int(height * 0.7)
            },
            "background": {
                "color": main_color
            },
            "components": []
        })
        
        return sections
    
    def _get_dominant_color(self, region: Image.Image) -> str:
        """Get dominant color dari region"""
        # Resize untuk speed
        small = region.resize((20, 20))
        stat = ImageStat.Stat(small)
        
        # Get average RGB
        avg_r = int(stat.mean[0])
        avg_g = int(stat.mean[1])
        avg_b = int(stat.mean[2])
        
        return f"#{avg_r:02x}{avg_g:02x}{avg_b:02x}"
    
    def _extract_basic_typography(self) -> Dict[str, Any]:
        """Extract basic typography info"""
        return {
            "title": {
                "size": "text-2xl",
                "weight": "bold"
            },
            "subtitle": {
                "size": "text-sm",
                "weight": "regular"
            },
            "body": {
                "size": "text-base",
                "weight": "regular"
            }
        }

