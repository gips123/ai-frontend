"""
Script untuk generate banyak data training
Membuat synthetic UI designs dan annotations
"""
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from typing import Dict, Any, List, Tuple


class TrainingDataGenerator:
    """
    Generator untuk membuat synthetic UI design images dan annotations
    """
    
    def __init__(self, output_dir: str = "./data/train"):
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.annotations_dir = self.output_dir / "annotations"
        
        # Create directories
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
    
    def _blend_colors(self, color1: str, color2: str, alpha: float) -> str:
        """Blend two hex colors"""
        def hex_to_rgb(hex_color):
            hex_color = hex_color.lstrip('#')
            return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        
        rgb1 = hex_to_rgb(color1)
        rgb2 = hex_to_rgb(color2)
        
        blended = tuple(int(c1 * (1 - alpha) + c2 * alpha) for c1, c2 in zip(rgb1, rgb2))
        return f"#{blended[0]:02x}{blended[1]:02x}{blended[2]:02x}"
    
    def generate_dataset(self, num_samples: int = 50):
        """
        Generate dataset dengan banyak variasi UI designs.
        
        Args:
            num_samples: Jumlah samples yang ingin dibuat
        """
        print(f"🎨 Generating {num_samples} training samples...")
        
        templates = [
            self._generate_login_page,
            self._generate_dashboard,
            self._generate_form_page,
            self._generate_landing_page,
            self._generate_profile_page,
            self._generate_settings_page,
        ]
        
        for i in range(num_samples):
            # Random template
            template_func = random.choice(templates)
            
            # Generate image and annotation
            image, annotation = template_func(i)
            
            # Save image
            image_path = self.images_dir / f"ui_design_{i:04d}.png"
            image.save(image_path)
            
            # Save annotation
            ann_path = self.annotations_dir / f"ui_design_{i:04d}.json"
            with open(ann_path, 'w', encoding='utf-8') as f:
                json.dump(annotation, f, indent=2, ensure_ascii=False)
            
            if (i + 1) % 10 == 0:
                print(f"  ✅ Generated {i + 1}/{num_samples} samples")
        
        print(f"\n✅ Dataset generation complete!")
        print(f"   Images: {self.images_dir}")
        print(f"   Annotations: {self.annotations_dir}")
        print(f"   Total: {num_samples} samples")
    
    def _generate_login_page(self, index: int) -> Tuple[Image.Image, Dict[str, Any]]:
        """Generate login page design"""
        width, height = 1920, 1080
        image = Image.new('RGB', (width, height), color='#F5F5F5')
        draw = ImageDraw.Draw(image)
        
        # Header
        header_color = random.choice(['#2F80ED', '#8B5CF6', '#10B981', '#F59E0B'])
        draw.rectangle([0, 0, width, 200], fill=header_color)
        
        # Logo/Title
        logo_x, logo_y = 60, 60
        draw.rectangle([logo_x, logo_y, logo_x+120, logo_y+40], fill='#FFFFFF', outline='#E0E0E0')
        
        # Main card (centered)
        card_width, card_height = 400, 500
        card_x = (width - card_width) // 2
        card_y = 250
        draw.rectangle([card_x, card_y, card_x+card_width, card_y+card_height], 
                      fill='#FFFFFF', outline='#E0E0E0')
        
        # Title in card
        title_y = card_y + 40
        draw.rectangle([card_x+50, title_y, card_x+350, title_y+40], fill='#E0E0E0')
        
        # Input fields
        input_y = title_y + 80
        for i in range(2):
            y = input_y + i * 70
            draw.rectangle([card_x+50, y, card_x+350, y+48], fill='#F9FAFB', outline='#E0E0E0')
        
        # Button
        button_y = input_y + 160
        draw.rectangle([card_x+50, button_y, card_x+350, button_y+48], fill=header_color)
        
        # Build annotation
        annotation = {
            "viewport": {"width": width, "height": height},
            "sections": [
                {
                    "id": "header",
                    "type": "header",
                    "position": {"x": 0, "y": 0, "width": width, "height": 200},
                    "background": {"color": header_color},
                    "components": [
                        {
                            "id": "logo",
                            "type": "image",
                            "position": {"x": logo_x, "y": logo_y, "width": 120, "height": 40},
                            "styles": {"backgroundColor": "#FFFFFF"}
                        }
                    ]
                },
                {
                    "id": "main",
                    "type": "main",
                    "position": {"x": 0, "y": 200, "width": width, "height": 880},
                    "background": {"color": "#F5F5F5"},
                    "components": [
                        {
                            "id": "login-card",
                            "type": "card",
                            "position": {"x": card_x, "y": card_y, "width": card_width, "height": card_height},
                            "styles": {"backgroundColor": "#FFFFFF", "borderRadius": "rounded-lg"},
                            "components": [
                                {
                                    "id": "title",
                                    "type": "text",
                                    "content": "Login",
                                    "position": {"x": 50, "y": 40, "width": 300, "height": 40},
                                    "styles": {"fontSize": "text-2xl", "fontWeight": "bold"}
                                },
                                {
                                    "id": "email-input",
                                    "type": "input",
                                    "position": {"x": 50, "y": 120, "width": 300, "height": 48},
                                    "placeholder": "Email",
                                    "styles": {"borderRadius": "rounded"}
                                },
                                {
                                    "id": "password-input",
                                    "type": "input",
                                    "position": {"x": 50, "y": 190, "width": 300, "height": 48},
                                    "placeholder": "Password",
                                    "styles": {"borderRadius": "rounded"}
                                },
                                {
                                    "id": "login-button",
                                    "type": "button",
                                    "content": "Login",
                                    "position": {"x": 50, "y": 270, "width": 300, "height": 48},
                                    "styles": {"backgroundColor": header_color, "color": "#FFFFFF", "borderRadius": "rounded"}
                                }
                            ]
                        }
                    ]
                }
            ],
            "colorPalette": {
                "primary": header_color,
                "background": "#F5F5F5",
                "white": "#FFFFFF",
                "gray": "#E0E0E0"
            },
            "typography": {
                "title": {"size": "text-2xl", "weight": "bold"},
                "body": {"size": "text-base", "weight": "regular"}
            }
        }
        
        return image, annotation
    
    def _generate_dashboard(self, index: int) -> Tuple[Image.Image, Dict[str, Any]]:
        """Generate dashboard design"""
        width, height = 1920, 1080
        image = Image.new('RGB', (width, height), color='#FFFFFF')
        draw = ImageDraw.Draw(image)
        
        # Sidebar
        sidebar_color = '#1F2937'
        sidebar_width = 250
        draw.rectangle([0, 0, sidebar_width, height], fill=sidebar_color)
        
        # Header
        header_color = '#FFFFFF'
        draw.rectangle([sidebar_width, 0, width, 80], fill=header_color, outline='#E5E7EB')
        
        # Main content
        content_x = sidebar_width + 40
        content_y = 120
        
        # Cards grid
        card_colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444']
        for i in range(4):
            x = content_x + (i % 2) * 450
            y = content_y + (i // 2) * 200
            draw.rectangle([x, y, x+400, y+150], fill=card_colors[i], outline='#E5E7EB')
        
        annotation = {
            "viewport": {"width": width, "height": height},
            "sections": [
                {
                    "id": "sidebar",
                    "type": "nav",
                    "position": {"x": 0, "y": 0, "width": sidebar_width, "height": height},
                    "background": {"color": sidebar_color},
                    "components": []
                },
                {
                    "id": "header",
                    "type": "header",
                    "position": {"x": sidebar_width, "y": 0, "width": width-sidebar_width, "height": 80},
                    "background": {"color": header_color},
                    "components": []
                },
                {
                    "id": "main",
                    "type": "main",
                    "position": {"x": sidebar_width, "y": 80, "width": width-sidebar_width, "height": 1000},
                    "background": {"color": "#FFFFFF"},
                    "components": [
                        {
                            "id": f"card_{i}",
                            "type": "card",
                            "position": {
                                "x": content_x + (i % 2) * 450,
                                "y": content_y + (i // 2) * 200,
                                "width": 400,
                                "height": 150
                            },
                            "styles": {"backgroundColor": card_colors[i]}
                        } for i in range(4)
                    ]
                }
            ],
            "colorPalette": {
                "primary": "#3B82F6",
                "secondary": "#10B981",
                "dark": sidebar_color,
                "white": "#FFFFFF"
            },
            "typography": {
                "title": {"size": "text-xl", "weight": "bold"},
                "body": {"size": "text-base", "weight": "regular"}
            }
        }
        
        return image, annotation
    
    def _generate_form_page(self, index: int) -> Tuple[Image.Image, Dict[str, Any]]:
        """Generate form page design"""
        width, height = 1920, 1080
        image = Image.new('RGB', (width, height), color='#F9FAFB')
        draw = ImageDraw.Draw(image)
        
        # Header
        header_color = random.choice(['#2563EB', '#7C3AED', '#059669'])
        draw.rectangle([0, 0, width, 100], fill=header_color)
        
        # Form card
        card_width, card_height = 600, 700
        card_x = (width - card_width) // 2
        card_y = 150
        draw.rectangle([card_x, card_y, card_x+card_width, card_y+card_height], 
                      fill='#FFFFFF', outline='#E5E7EB')
        
        # Form fields
        field_y = card_y + 60
        for i in range(5):
            y = field_y + i * 80
            draw.rectangle([card_x+50, y, card_x+550, y+48], fill='#F9FAFB', outline='#E5E7EB')
        
        # Submit button
        button_y = field_y + 400
        draw.rectangle([card_x+50, button_y, card_x+550, button_y+48], fill=header_color)
        
        annotation = {
            "viewport": {"width": width, "height": height},
            "sections": [
                {
                    "id": "header",
                    "type": "header",
                    "position": {"x": 0, "y": 0, "width": width, "height": 100},
                    "background": {"color": header_color},
                    "components": []
                },
                {
                    "id": "main",
                    "type": "main",
                    "position": {"x": 0, "y": 100, "width": width, "height": 980},
                    "background": {"color": "#F9FAFB"},
                    "components": [
                        {
                            "id": "form-card",
                            "type": "card",
                            "position": {"x": card_x, "y": card_y, "width": card_width, "height": card_height},
                            "styles": {"backgroundColor": "#FFFFFF", "borderRadius": "rounded-lg"},
                            "components": [
                                {
                                    "id": f"field_{i}",
                                    "type": "input",
                                    "position": {"x": 50, "y": 60+i*80, "width": 500, "height": 48},
                                    "styles": {"borderRadius": "rounded"}
                                } for i in range(5)
                            ] + [
                                {
                                    "id": "submit-button",
                                    "type": "button",
                                    "content": "Submit",
                                    "position": {"x": 50, "y": 460, "width": 500, "height": 48},
                                    "styles": {"backgroundColor": header_color, "color": "#FFFFFF", "borderRadius": "rounded"}
                                }
                            ]
                        }
                    ]
                }
            ],
            "colorPalette": {
                "primary": header_color,
                "background": "#F9FAFB",
                "white": "#FFFFFF"
            },
            "typography": {
                "title": {"size": "text-xl", "weight": "bold"},
                "body": {"size": "text-base", "weight": "regular"}
            }
        }
        
        return image, annotation
    
    def _generate_landing_page(self, index: int) -> Tuple[Image.Image, Dict[str, Any]]:
        """Generate landing page design"""
        width, height = 1920, 1080
        image = Image.new('RGB', (width, height), color='#FFFFFF')
        draw = ImageDraw.Draw(image)
        
        # Hero section
        hero_color = random.choice(['#6366F1', '#EC4899', '#14B8A6'])
        draw.rectangle([0, 0, width, 600], fill=hero_color)
        
        # Navigation
        nav_y = 40
        # Use semi-transparent white (blend with hero color)
        nav_color = self._blend_colors(hero_color, '#FFFFFF', 0.1)
        draw.rectangle([60, nav_y, width-60, nav_y+60], fill=nav_color, outline='#FFFFFF')
        
        # Hero content
        hero_text_y = 200
        draw.rectangle([width//2-300, hero_text_y, width//2+300, hero_text_y+60], fill='#FFFFFF')
        subtitle_color = self._blend_colors(hero_color, '#FFFFFF', 0.8)
        draw.rectangle([width//2-200, hero_text_y+100, width//2+200, hero_text_y+140], fill=subtitle_color)
        
        # Features section
        features_y = 650
        for i in range(3):
            x = 200 + i * 500
            draw.rectangle([x, features_y, x+400, features_y+200], fill='#F3F4F6', outline='#E5E7EB')
        
        annotation = {
            "viewport": {"width": width, "height": height},
            "sections": [
                {
                    "id": "hero",
                    "type": "header",
                    "position": {"x": 0, "y": 0, "width": width, "height": 600},
                    "background": {"color": hero_color},
                    "components": [
                        {
                            "id": "nav",
                            "type": "nav",
                            "position": {"x": 60, "y": nav_y, "width": width-120, "height": 60},
                            "styles": {"backgroundColor": "#FFFFFF", "opacity": "0.1"}
                        },
                        {
                            "id": "hero-title",
                            "type": "text",
                            "content": "Welcome",
                            "position": {"x": width//2-300, "y": hero_text_y, "width": 600, "height": 60},
                            "styles": {"color": "#FFFFFF", "fontSize": "text-4xl", "fontWeight": "bold"}
                        },
                        {
                            "id": "hero-subtitle",
                            "type": "text",
                            "content": "Get started today",
                            "position": {"x": width//2-200, "y": hero_text_y+100, "width": 400, "height": 40},
                            "styles": {"color": "#FFFFFF", "fontSize": "text-lg"}
                        }
                    ]
                },
                {
                    "id": "features",
                    "type": "main",
                    "position": {"x": 0, "y": 600, "width": width, "height": 480},
                    "background": {"color": "#FFFFFF"},
                    "components": [
                        {
                            "id": f"feature_{i}",
                            "type": "card",
                            "position": {"x": 200+i*500, "y": 50, "width": 400, "height": 200},
                            "styles": {"backgroundColor": "#F3F4F6", "borderRadius": "rounded-lg"}
                        } for i in range(3)
                    ]
                }
            ],
            "colorPalette": {
                "primary": hero_color,
                "white": "#FFFFFF",
                "gray": "#F3F4F6"
            },
            "typography": {
                "title": {"size": "text-4xl", "weight": "bold"},
                "subtitle": {"size": "text-lg", "weight": "regular"}
            }
        }
        
        return image, annotation
    
    def _generate_profile_page(self, index: int) -> Tuple[Image.Image, Dict[str, Any]]:
        """Generate profile page design"""
        width, height = 1920, 1080
        image = Image.new('RGB', (width, height), color='#F9FAFB')
        draw = ImageDraw.Draw(image)
        
        # Header
        header_color = '#FFFFFF'
        draw.rectangle([0, 0, width, 80], fill=header_color, outline='#E5E7EB')
        
        # Profile card
        card_x, card_y = 100, 150
        card_width, card_height = 800, 600
        draw.rectangle([card_x, card_y, card_x+card_width, card_y+card_height], 
                      fill='#FFFFFF', outline='#E5E7EB')
        
        # Avatar
        avatar_x, avatar_y = card_x + 50, card_y + 50
        draw.ellipse([avatar_x, avatar_y, avatar_x+120, avatar_y+120], fill='#E5E7EB')
        
        # Info fields
        info_y = avatar_y + 150
        for i in range(4):
            y = info_y + i * 60
            draw.rectangle([card_x+50, y, card_x+750, y+40], fill='#F9FAFB', outline='#E5E7EB')
        
        annotation = {
            "viewport": {"width": width, "height": height},
            "sections": [
                {
                    "id": "header",
                    "type": "header",
                    "position": {"x": 0, "y": 0, "width": width, "height": 80},
                    "background": {"color": header_color},
                    "components": []
                },
                {
                    "id": "main",
                    "type": "main",
                    "position": {"x": 0, "y": 80, "width": width, "height": 1000},
                    "background": {"color": "#F9FAFB"},
                    "components": [
                        {
                            "id": "profile-card",
                            "type": "card",
                            "position": {"x": card_x, "y": card_y, "width": card_width, "height": card_height},
                            "styles": {"backgroundColor": "#FFFFFF", "borderRadius": "rounded-lg"},
                            "components": [
                                {
                                    "id": "avatar",
                                    "type": "image",
                                    "position": {"x": 50, "y": 50, "width": 120, "height": 120},
                                    "styles": {"borderRadius": "circle"}
                                }
                            ] + [
                                {
                                    "id": f"info_{i}",
                                    "type": "text",
                                    "position": {"x": 50, "y": 200+i*60, "width": 700, "height": 40},
                                    "styles": {"fontSize": "text-base"}
                                } for i in range(4)
                            ]
                        }
                    ]
                }
            ],
            "colorPalette": {
                "primary": "#3B82F6",
                "white": "#FFFFFF",
                "gray": "#F9FAFB"
            },
            "typography": {
                "title": {"size": "text-2xl", "weight": "bold"},
                "body": {"size": "text-base", "weight": "regular"}
            }
        }
        
        return image, annotation
    
    def _generate_settings_page(self, index: int) -> Tuple[Image.Image, Dict[str, Any]]:
        """Generate settings page design"""
        width, height = 1920, 1080
        image = Image.new('RGB', (width, height), color='#FFFFFF')
        draw = ImageDraw.Draw(image)
        
        # Sidebar
        sidebar_width = 250
        draw.rectangle([0, 0, sidebar_width, height], fill='#F9FAFB', outline='#E5E7EB')
        
        # Main content
        content_x = sidebar_width + 40
        content_y = 100
        
        # Settings sections
        for i in range(5):
            y = content_y + i * 120
            draw.rectangle([content_x, y, width-40, y+80], fill='#FFFFFF', outline='#E5E7EB')
            draw.rectangle([content_x+20, y+20, width-60, y+40], fill='#F3F4F6')
            draw.rectangle([content_x+20, y+50, width-200, y+70], fill='#F9FAFB', outline='#E5E7EB')
        
        annotation = {
            "viewport": {"width": width, "height": height},
            "sections": [
                {
                    "id": "sidebar",
                    "type": "nav",
                    "position": {"x": 0, "y": 0, "width": sidebar_width, "height": height},
                    "background": {"color": "#F9FAFB"},
                    "components": []
                },
                {
                    "id": "main",
                    "type": "main",
                    "position": {"x": sidebar_width, "y": 0, "width": width-sidebar_width, "height": height},
                    "background": {"color": "#FFFFFF"},
                    "components": [
                        {
                            "id": f"setting_{i}",
                            "type": "card",
                            "position": {"x": 40, "y": 100+i*120, "width": width-sidebar_width-80, "height": 80},
                            "styles": {"backgroundColor": "#FFFFFF", "borderRadius": "rounded"},
                            "components": [
                                {
                                    "id": f"label_{i}",
                                    "type": "text",
                                    "position": {"x": 20, "y": 20, "width": 600, "height": 20},
                                    "styles": {"fontSize": "text-base", "fontWeight": "bold"}
                                },
                                {
                                    "id": f"input_{i}",
                                    "type": "input",
                                    "position": {"x": 20, "y": 50, "width": 400, "height": 20},
                                    "styles": {"borderRadius": "rounded"}
                                }
                            ]
                        } for i in range(5)
                    ]
                }
            ],
            "colorPalette": {
                "primary": "#3B82F6",
                "white": "#FFFFFF",
                "gray": "#F9FAFB"
            },
            "typography": {
                "title": {"size": "text-xl", "weight": "bold"},
                "body": {"size": "text-base", "weight": "regular"}
            }
        }
        
        return image, annotation


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate training data")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of samples to generate")
    parser.add_argument("--output_dir", type=str, default="./data/train", help="Output directory")
    
    args = parser.parse_args()
    
    generator = TrainingDataGenerator(args.output_dir)
    generator.generate_dataset(args.num_samples)
    
    print(f"\n✅ Generated {args.num_samples} training samples!")
    print(f"\nNext step: Train model with more data")
    print(f"  python train.py --data_dir ./data --epochs 50 --batch_size 8")


if __name__ == "__main__":
    main()

