"""
Code generation module - Converts structured layout to HTML/Tailwind CSS
"""
import json
from typing import Dict, Any
from pathlib import Path


class CodeGenerator:
    """
    Generates HTML code from structured layout.
    Converts Structured Layout → Code (HTML + Tailwind CSS)
    """
    
    def __init__(self, framework: str = "tailwind"):
        """
        Initialize code generator.
        
        Args:
            framework: CSS framework to use (default: "tailwind")
        """
        self.framework = framework
    
    def generate_code(self, layout_path: str, output_path: str) -> str:
        """
        Generate HTML code from layout JSON.
        
        Args:
            layout_path: Path to layout JSON file
            output_path: Path to save generated HTML file
            
        Returns:
            Generated HTML code as string
        """
        # Load layout
        with open(layout_path, 'r', encoding='utf-8') as f:
            layout = json.load(f)
        
        # Generate HTML
        html_code = self._generate_html(layout)
        
        # Save to file
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_code)
        
        return html_code
    
    def _generate_html(self, layout: Dict[str, Any]) -> str:
        """
        Generate HTML from layout structure.
        
        Args:
            layout: Layout dictionary
            
        Returns:
            HTML code string
        """
        sections = layout.get("sections", [])
        color_palette = layout.get("colorPalette", {})
        
        html_parts = [
            self._generate_html_head(),
            "<body>"
        ]
        
        # Generate sections
        for section in sections:
            html_parts.append(self._generate_section_html(section, color_palette))
        
        html_parts.extend([
            "</body>",
            "</html>"
        ])
        
        return "\n".join(html_parts)
    
    def _generate_html_head(self) -> str:
        """Generate HTML head with Tailwind CSS"""
        return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Generated UI</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>"""
    
    def _generate_section_html(
        self,
        section: Dict[str, Any],
        color_palette: Dict[str, str]
    ) -> str:
        """
        Generate HTML for a section.
        
        Args:
            section: Section dictionary
            color_palette: Color palette dictionary
            
        Returns:
            HTML string for the section
        """
        section_type = section.get("type", "div")
        position = section.get("position", {})
        background = section.get("background", {})
        components = section.get("components", [])
        
        # Build Tailwind classes
        classes = self._build_tailwind_classes(position, background, section.get("styles", {}))
        
        # Generate section tag
        tag = section_type if section_type in ["header", "main", "footer", "nav", "section"] else "div"
        
        html_parts = [f'<{tag} class="{classes}">']
        
        # Generate components
        for component in components:
            html_parts.append(self._generate_component_html(component, color_palette))
        
        html_parts.append(f'</{tag}>')
        
        return "\n".join(html_parts)
    
    def _generate_component_html(
        self,
        component: Dict[str, Any],
        color_palette: Dict[str, str]
    ) -> str:
        """
        Generate HTML for a component.
        
        Args:
            component: Component dictionary
            color_palette: Color palette dictionary
            
        Returns:
            HTML string for the component
        """
        component_type = component.get("type", "div")
        position = component.get("position", {})
        styles = component.get("styles", {})
        
        # Build Tailwind classes
        classes = self._build_tailwind_classes(position, {}, styles)
        
        # Generate based on component type
        if component_type == "text":
            content = component.get("content", "")
            return f'<p class="{classes}">{content}</p>'
        
        elif component_type == "button":
            content = component.get("content", "")
            return f'<button class="{classes}">{content}</button>'
        
        elif component_type == "input":
            placeholder = component.get("placeholder", "")
            input_id = component.get("id", "")
            return f'<input type="text" id="{input_id}" placeholder="{placeholder}" class="{classes}">'
        
        elif component_type == "card":
            sub_components = component.get("components", [])
            html_parts = [f'<div class="{classes}">']
            for sub_comp in sub_components:
                html_parts.append(self._generate_component_html(sub_comp, color_palette))
            html_parts.append('</div>')
            return "\n".join(html_parts)
        
        else:
            return f'<div class="{classes}"></div>'
    
    def _build_tailwind_classes(
        self,
        position: Dict[str, int],
        background: Dict[str, Any],
        styles: Dict[str, Any]
    ) -> str:
        """
        Build Tailwind CSS classes from position, background, and styles.
        
        Args:
            position: Position dictionary with x, y, width, height
            background: Background dictionary
            styles: Styles dictionary
            
        Returns:
            Space-separated Tailwind classes
        """
        classes = []
        
        # Position classes
        if position:
            w = position.get("width", 0)
            h = position.get("height", 0)
            if w > 0:
                classes.append(f"w-[{w}px]")
            if h > 0:
                classes.append(f"h-[{h}px]")
        
        # Background
        if background.get("color"):
            bg_color = background["color"]
            classes.append(f"bg-[{bg_color}]")
        
        # Text color
        if styles.get("color"):
            text_color = styles["color"]
            classes.append(f"text-[{text_color}]")
        
        # Font size
        font_size = styles.get("fontSize", "")
        if font_size:
            classes.append(font_size)
        
        # Font weight
        font_weight = styles.get("fontWeight", "")
        if font_weight == "bold":
            classes.append("font-bold")
        elif font_weight == "regular":
            classes.append("font-normal")
        
        # Border radius
        if styles.get("borderRadius") == "rounded":
            classes.append("rounded")
        elif styles.get("borderRadius") == "rounded-lg":
            classes.append("rounded-lg")
        elif styles.get("borderRadius") == "circle":
            classes.append("rounded-full")
        
        # Padding
        if styles.get("paddingLeft") == "with-icon":
            classes.append("pl-10")
        if styles.get("paddingRight") == "with-icon":
            classes.append("pr-10")
        
        # Text align
        if styles.get("textAlign") == "center":
            classes.append("text-center")
        
        return " ".join(classes)

