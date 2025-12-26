"""
Vision-to-Layout Model Architecture
CNN Backbone + Transformer Decoder untuk generate structured layout
"""
import torch
import torch.nn as nn
import torchvision.models as models
from transformers import GPT2LMHeadModel, GPT2Config
from typing import Dict, Any, Optional
import json


class VisionToLayoutModel(nn.Module):
    """
    Model untuk mengkonversi gambar UI menjadi structured layout JSON.
    
    Architecture:
    - CNN Backbone (ResNet/EfficientNet) untuk feature extraction
    - Transformer Decoder untuk generate structured output
    - Multi-head output untuk components, colors, typography
    """
    
    def __init__(
        self,
        backbone_name: str = "resnet50",
        hidden_size: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_components: int = 50,
        vocab_size: int = 50257,  # GPT2 vocab size
        pretrained: bool = True
    ):
        """
        Initialize model.
        
        Args:
            backbone_name: CNN backbone name (resnet50, efficientnet_b0, etc.)
            hidden_size: Hidden dimension size
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            max_components: Maximum number of components to detect
            vocab_size: Vocabulary size for text generation
            pretrained: Use pretrained backbone
        """
        super().__init__()
        
        # CNN Backbone untuk feature extraction
        self.backbone = self._create_backbone(backbone_name, pretrained)
        backbone_out_features = self._get_backbone_features(backbone_name)
        
        # Projection layer
        self.visual_projection = nn.Linear(backbone_out_features, hidden_size)
        
        # Transformer Decoder untuk generate structured output
        config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=1024,
            n_embd=hidden_size,
            n_layer=num_layers,
            n_head=num_heads,
            n_inner=hidden_size * 4,
        )
        self.transformer = GPT2LMHeadModel(config)
        
        # Component detection head
        self.component_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, max_components * 8)  # x, y, w, h, type, conf, style1, style2
        )
        
        # Color extraction head
        self.color_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 20)  # 10 colors (RGB each)
        )
        
        # Typography head
        self.typography_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 10)  # Typography features
        )
        
        # Layout structure head
        self.layout_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 256)  # Layout encoding
        )
        
    def _create_backbone(self, name: str, pretrained: bool):
        """Create CNN backbone"""
        if name.startswith("resnet"):
            if name == "resnet50":
                model = models.resnet50(pretrained=pretrained)
                return nn.Sequential(*list(model.children())[:-2])  # Remove avgpool and fc
            elif name == "resnet34":
                model = models.resnet34(pretrained=pretrained)
                return nn.Sequential(*list(model.children())[:-2])
        elif name.startswith("efficientnet"):
            try:
                if name == "efficientnet_b0":
                    model = models.efficientnet_b0(pretrained=pretrained)
                    return model.features
            except:
                pass
        
        # Default to ResNet50
        model = models.resnet50(pretrained=pretrained)
        return nn.Sequential(*list(model.children())[:-2])
    
    def _get_backbone_features(self, name: str) -> int:
        """Get backbone output feature size"""
        if name.startswith("resnet50"):
            return 2048
        elif name.startswith("resnet34"):
            return 512
        elif name.startswith("efficientnet"):
            return 1280
        return 2048  # Default
    
    def forward(
        self,
        images: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            images: Batch of images [B, C, H, W]
            input_ids: Optional text input for generation
            attention_mask: Optional attention mask
            
        Returns:
            Dictionary with model outputs
        """
        batch_size = images.size(0)
        
        # Extract visual features
        visual_features = self.backbone(images)  # [B, C, H', W']
        
        # Global average pooling
        visual_features = nn.functional.adaptive_avg_pool2d(visual_features, (1, 1))
        visual_features = visual_features.view(batch_size, -1)  # [B, C]
        
        # Project to hidden size
        visual_embeds = self.visual_projection(visual_features)  # [B, hidden_size]
        
        # Expand for sequence length
        seq_length = 128  # Fixed sequence length for now
        visual_embeds = visual_embeds.unsqueeze(1).expand(-1, seq_length, -1)  # [B, seq_len, hidden_size]
        
        # Transformer forward
        if input_ids is not None:
            outputs = self.transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=visual_embeds
            )
            hidden_states = outputs.last_hidden_state
        else:
            # Use visual embeddings directly
            hidden_states = visual_embeds
        
        # Pool hidden states (mean pooling)
        pooled_hidden = hidden_states.mean(dim=1)  # [B, hidden_size]
        
        # Multi-head outputs
        components = self.component_head(pooled_hidden)  # [B, max_components * 8]
        colors = self.color_head(pooled_hidden)  # [B, 20]
        typography = self.typography_head(pooled_hidden)  # [B, 10]
        layout = self.layout_head(pooled_hidden)  # [B, 256]
        
        # Text generation (if input_ids provided)
        text_logits = None
        if input_ids is not None:
            text_logits = outputs.logits
        
        return {
            "components": components,
            "colors": colors,
            "typography": typography,
            "layout": layout,
            "text_logits": text_logits,
            "hidden_states": hidden_states
        }
    
    def generate_description(self, images: torch.Tensor, max_length: int = 512) -> str:
        """
        Generate text description from images.
        
        Args:
            images: Batch of images
            max_length: Maximum generation length
            
        Returns:
            Generated description text
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(images)
            # TODO: Implement text generation from logits
            # For now, return placeholder
            return "Generated description from model"
    
    def predict_layout(self, images: torch.Tensor) -> Dict[str, Any]:
        """
        Predict layout structure from images.
        
        Args:
            images: Batch of images
            
        Returns:
            Dictionary with predicted layout structure
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(images)
            
            # Parse outputs to structured format
            batch_size = images.size(0)
            results = []
            
            for i in range(batch_size):
                # Parse components
                comps = outputs["components"][i].view(-1, 8)  # [max_components, 8]
                components = self._parse_components(comps)
                
                # Parse colors
                colors = self._parse_colors(outputs["colors"][i])
                
                # Parse typography
                typography = self._parse_typography(outputs["typography"][i])
                
                # Parse layout
                layout = self._parse_layout(outputs["layout"][i])
                
                results.append({
                    "components": components,
                    "colors": colors,
                    "typography": typography,
                    "layout": layout
                })
            
            return results[0] if batch_size == 1 else results
    
    def _parse_components(self, comp_tensor: torch.Tensor) -> list:
        """Parse component tensor to list of components"""
        components = []
        max_components = 50
        
        # Convert tensor to numpy for easier processing
        comp_array = comp_tensor.cpu().numpy()
        
        for i in range(max_components):
            comp_data = comp_array[i]
            # Check if component is valid (confidence > threshold)
            if comp_data[5] > 0.1:  # Confidence threshold
                # Denormalize and clamp to valid ranges
                x = max(0, int(comp_data[0] * 1920))
                y = max(0, int(comp_data[1] * 1080))
                width = max(10, min(int(comp_data[2] * 1920), 1920 - x))  # Clamp width
                height = max(10, min(int(comp_data[3] * 1080), 1080 - y))  # Clamp height
                
                # Only add if position and size are valid and reasonable
                if (width > 10 and height > 10 and 
                    x >= 0 and y >= 0 and 
                    x < 1920 and y < 1080 and
                    x + width <= 1920 and y + height <= 1080):
                    component = {
                        "id": f"component_{i}",
                        "type": self._id_to_component_type(comp_data[4]),
                        "position": {
                            "x": x,
                            "y": y,
                            "width": width,
                            "height": height
                        },
                        "styles": {
                            "color": self._id_to_color(comp_data[6]),
                            "fontSize": self._id_to_font_size(comp_data[7])
                        }
                    }
                    components.append(component)
        
        return components
    
    def _parse_colors(self, color_tensor: torch.Tensor) -> dict:
        """Parse color tensor to color palette"""
        colors = {}
        color_array = color_tensor.cpu().numpy()
        
        color_names = ["primary", "secondary", "accent", "background", "text", 
                      "border", "highlight", "muted", "success", "error"]
        
        for i in range(min(10, len(color_array) // 2)):
            r = int(color_array[i * 2] * 255)
            g = int(color_array[i * 2 + 1] * 255) if i * 2 + 1 < len(color_array) else r
            b = int(color_array[i * 2 + 1] * 255) if i * 2 + 1 < len(color_array) else r
            
            # Simple RGB to hex
            hex_color = f"#{r:02x}{g:02x}{b:02x}"
            if i < len(color_names):
                colors[color_names[i]] = hex_color
        
        return colors
    
    def _parse_typography(self, typo_tensor: torch.Tensor) -> dict:
        """Parse typography tensor to typography dict"""
        typography = {}
        typo_array = typo_tensor.cpu().numpy()
        
        typo_names = ["title", "subtitle", "body", "label", "button"]
        
        for i in range(min(5, len(typo_array) // 2)):
            size_id = int(typo_array[i * 2]) if i * 2 < len(typo_array) else 2
            weight_id = int(typo_array[i * 2 + 1]) if i * 2 + 1 < len(typo_array) else 0
            
            if i < len(typo_names):
                typography[typo_names[i]] = {
                    "size": self._id_to_font_size(size_id),
                    "weight": "bold" if weight_id > 0.5 else "regular"
                }
        
        return typography
    
    def _parse_layout(self, layout_tensor: torch.Tensor) -> dict:
        """Parse layout tensor to layout structure"""
        layout = {
            "sections": []
        }
        layout_array = layout_tensor.cpu().numpy()
        
        # Parse sections (assuming 10 sections max, 4 values each: x, y, w, h)
        for i in range(min(10, len(layout_array) // 4)):
            x = layout_array[i * 4] * 1920 if i * 4 < len(layout_array) else 0
            y = layout_array[i * 4 + 1] * 1080 if i * 4 + 1 < len(layout_array) else 0
            w = layout_array[i * 4 + 2] * 1920 if i * 4 + 2 < len(layout_array) else 1920
            h = layout_array[i * 4 + 3] * 1080 if i * 4 + 3 < len(layout_array) else 1080
            
            if w > 0 and h > 0:  # Valid section
                section = {
                    "id": f"section_{i}",
                    "type": "section",
                    "position": {
                        "x": int(x),
                        "y": int(y),
                        "width": int(w),
                        "height": int(h)
                    },
                    "background": {
                        "color": "#FFFFFF"
                    },
                    "components": []
                }
                layout["sections"].append(section)
        
        return layout
    
    def _id_to_component_type(self, type_id: float) -> str:
        """Convert component type ID to string"""
        type_map = {
            0.0: "button",
            1.0: "input",
            2.0: "text",
            3.0: "card",
            4.0: "image",
            5.0: "icon",
            6.0: "div"
        }
        return type_map.get(round(type_id), "div")
    
    def _id_to_color(self, color_id: float) -> str:
        """Convert color ID to hex color"""
        # Simple mapping - bisa diimprove
        colors = ["#000000", "#FFFFFF", "#2F80ED", "#333333", "#828282", "#E0F2FE"]
        idx = min(int(color_id * len(colors)), len(colors) - 1)
        return colors[idx]
    
    def _id_to_font_size(self, size_id: float) -> str:
        """Convert font size ID to Tailwind class"""
        size_map = {
            0.0: "text-xs",
            1.0: "text-sm",
            2.0: "text-base",
            3.0: "text-lg",
            4.0: "text-xl",
            5.0: "text-2xl",
            6.0: "text-3xl"
        }
        return size_map.get(round(size_id), "text-base")


def create_model(
    backbone: str = "resnet50",
    hidden_size: int = 512,
    pretrained: bool = True
) -> VisionToLayoutModel:
    """
    Factory function to create model.
    
    Args:
        backbone: Backbone name
        hidden_size: Hidden dimension
        pretrained: Use pretrained weights
        
    Returns:
        Initialized model
    """
    model = VisionToLayoutModel(
        backbone_name=backbone,
        hidden_size=hidden_size,
        pretrained=pretrained
    )
    return model

