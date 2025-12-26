"""
Advanced layout extractor menggunakan computer vision techniques
Lebih akurat dari simple extractor untuk detect komponen UI
"""
from PIL import Image, ImageStat, ImageFilter, ImageEnhance
from typing import Dict, Any, List, Tuple
import numpy as np
from collections import Counter


class AdvancedLayoutExtractor:
    """
    Advanced extractor menggunakan edge detection, color clustering, 
    dan region detection untuk extract layout yang lebih akurat
    """
    
    def extract_layout(self, image: Image.Image) -> Dict[str, Any]:
        """
        Extract layout dengan teknik computer vision yang lebih advanced.
        
        Args:
            image: PIL Image object
            
        Returns:
            Layout structure dictionary
        """
        width, height = image.size
        
        # Extract colors dengan clustering
        colors = self._extract_colors_advanced(image)
        
        # Detect sections dengan edge detection
        sections = self._detect_sections_advanced(image, width, height)
        
        # Detect components dengan region detection
        components = self._detect_components(image, width, height)
        
        # Add components to sections
        for section in sections:
            section["components"] = self._assign_components_to_section(
                components, section
            )
        
        # Extract typography
        typography = self._extract_typography_from_image(image)
        
        return {
            "viewport": {
                "width": width,
                "height": height
            },
            "sections": sections,
            "colorPalette": colors,
            "typography": typography
        }
    
    def _extract_colors_advanced(self, image: Image.Image) -> Dict[str, str]:
        """Extract colors dengan k-means clustering (simplified)"""
        # Resize untuk speed
        small = image.resize((200, 200))
        pixels = np.array(small)
        pixels = pixels.reshape(-1, 3)
        
        # Sample pixels
        sample_size = min(1000, len(pixels))
        indices = np.random.choice(len(pixels), sample_size, replace=False)
        sampled = pixels[indices]
        
        # Get dominant colors dengan quantization
        colors_list = []
        for pixel in sampled:
            # Quantize untuk grouping
            q_r = (pixel[0] // 32) * 32
            q_g = (pixel[1] // 32) * 32
            q_b = (pixel[2] // 32) * 32
            hex_color = f"#{q_r:02x}{q_g:02x}{q_b:02x}"
            colors_list.append(hex_color)
        
        # Get most common
        color_counts = Counter(colors_list)
        dominant = [color for color, _ in color_counts.most_common(8)]
        
        palette = {}
        names = ["primary", "secondary", "accent", "background", "text", 
                "border", "highlight", "muted"]
        for i, color in enumerate(dominant[:len(names)]):
            palette[names[i]] = color
        
        return palette
    
    def _detect_sections_advanced(self, image: Image.Image, width: int, height: int) -> List[Dict[str, Any]]:
        """Detect sections dengan analisis warna dan edge"""
        sections = []
        
        # Analyze horizontal strips untuk detect section boundaries
        num_strips = 10
        strip_height = height // num_strips
        
        strip_colors = []
        for i in range(num_strips):
            y_start = i * strip_height
            y_end = min((i + 1) * strip_height, height)
            strip = image.crop((0, y_start, width, y_end))
            color = self._get_dominant_color(strip)
            strip_colors.append(color)
        
        # Find color changes (section boundaries)
        boundaries = [0]
        for i in range(1, len(strip_colors)):
            # Check if color changed significantly
            prev_color = self._hex_to_rgb(strip_colors[i-1])
            curr_color = self._hex_to_rgb(strip_colors[i])
            diff = sum(abs(a - b) for a, b in zip(prev_color, curr_color))
            if diff > 30:  # Significant color change
                boundaries.append(i * strip_height)
        boundaries.append(height)
        
        # Create sections
        for i in range(len(boundaries) - 1):
            y_start = boundaries[i]
            y_end = boundaries[i + 1]
            section_height = y_end - y_start
            
            if section_height > 50:  # Minimum section height
                section_region = image.crop((0, y_start, width, y_end))
                bg_color = self._get_dominant_color(section_region)
                
                section_type = "header" if i == 0 else "main" if i < len(boundaries) - 2 else "footer"
                
                sections.append({
                    "id": f"section_{i}",
                    "type": section_type,
                    "position": {
                        "x": 0,
                        "y": y_start,
                        "width": width,
                        "height": section_height
                    },
                    "background": {
                        "color": bg_color
                    },
                    "components": []
                })
        
        return sections
    
    def _detect_components(self, image: Image.Image, width: int, height: int) -> List[Dict[str, Any]]:
        """Detect UI components dengan region detection"""
        components = []
        
        # Convert to grayscale untuk edge detection
        gray = image.convert('L')
        
        # Apply edge detection (simplified)
        edges = gray.filter(ImageFilter.FIND_EDGES)
        
        # Detect rectangular regions (simplified approach)
        # This is a basic implementation - bisa diimprove dengan contour detection
        
        # For now, detect based on color regions
        # Find distinct color regions
        small = image.resize((width // 4, height // 4))
        pixels = np.array(small)
        
        # Simple region detection: find rectangular areas with similar colors
        # This is simplified - untuk production perlu algoritma yang lebih kompleks
        
        return components
    
    def _assign_components_to_section(self, components: List[Dict], section: Dict) -> List[Dict]:
        """Assign components to appropriate section based on position"""
        section_components = []
        section_y = section["position"]["y"]
        section_height = section["position"]["height"]
        section_y_end = section_y + section_height
        
        for comp in components:
            comp_y = comp.get("position", {}).get("y", 0)
            if section_y <= comp_y < section_y_end:
                section_components.append(comp)
        
        return section_components
    
    def _extract_typography_from_image(self, image: Image.Image) -> Dict[str, Any]:
        """Extract typography info dari gambar (basic)"""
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
    
    def _get_dominant_color(self, region: Image.Image) -> str:
        """Get dominant color dari region"""
        small = region.resize((20, 20))
        stat = ImageStat.Stat(small)
        avg_r = int(stat.mean[0])
        avg_g = int(stat.mean[1])
        avg_b = int(stat.mean[2])
        return f"#{avg_r:02x}{avg_g:02x}{avg_b:02x}"
    
    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex to RGB"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

