"""
Utility script to prepare dataset for training
Creates directory structure and helps organize images and annotations
"""
import json
import shutil
from pathlib import Path
from typing import List, Tuple
import random


def create_dataset_structure(base_dir: str = "./data"):
    """
    Create dataset directory structure.
    
    Structure:
    data/
    ├── train/
    │   ├── images/
    │   └── annotations/
    ├── val/
    │   ├── images/
    │   └── annotations/
    └── test/
        ├── images/
        └── annotations/
    """
    base_path = Path(base_dir)
    
    splits = ["train", "val", "test"]
    subdirs = ["images", "annotations"]
    
    for split in splits:
        for subdir in subdirs:
            dir_path = base_path / split / subdir
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"Created: {dir_path}")
    
    print(f"\n✅ Dataset structure created at {base_path}")
    print("\nNext steps:")
    print("1. Place your UI design images in data/train/images/")
    print("2. Create corresponding JSON annotations in data/train/annotations/")
    print("3. Use the same structure for val/ and test/ splits")


def split_dataset(
    images_dir: str,
    annotations_dir: str,
    output_dir: str = "./data",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
):
    """
    Split dataset into train/val/test.
    
    Args:
        images_dir: Directory containing all images
        annotations_dir: Directory containing all annotations
        output_dir: Output directory for split dataset
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
    """
    images_path = Path(images_dir)
    annotations_path = Path(annotations_dir)
    output_path = Path(output_dir)
    
    # Find all image files
    image_files = list(images_path.glob("*.png")) + list(images_path.glob("*.jpg"))
    
    # Shuffle
    random.shuffle(image_files)
    
    # Calculate split sizes
    total = len(image_files)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    # Split
    train_images = image_files[:train_size]
    val_images = image_files[train_size:train_size + val_size]
    test_images = image_files[train_size + val_size:]
    
    # Copy files
    splits = [
        ("train", train_images),
        ("val", val_images),
        ("test", test_images)
    ]
    
    for split_name, images in splits:
        for img_path in images:
            # Copy image
            dst_img = output_path / split_name / "images" / img_path.name
            shutil.copy2(img_path, dst_img)
            
            # Copy annotation if exists
            ann_path = annotations_path / f"{img_path.stem}.json"
            if ann_path.exists():
                dst_ann = output_path / split_name / "annotations" / ann_path.name
                shutil.copy2(ann_path, dst_ann)
            else:
                print(f"Warning: Annotation not found for {img_path.name}")
    
    print(f"\n✅ Dataset split completed:")
    print(f"  Train: {len(train_images)} samples")
    print(f"  Val: {len(val_images)} samples")
    print(f"  Test: {len(test_images)} samples")


def create_annotation_template(output_path: str = "annotation_template.json"):
    """
    Create annotation template JSON file.
    """
    template = {
        "viewport": {
            "width": 1920,
            "height": 1080
        },
        "sections": [
            {
                "id": "header",
                "type": "header",
                "position": {
                    "x": 0,
                    "y": 0,
                    "width": 1920,
                    "height": 324
                },
                "background": {
                    "color": "#2F80ED"
                },
                "components": [
                    {
                        "id": "logo",
                        "type": "text",
                        "content": "Logo Text",
                        "position": {
                            "x": 60,
                            "y": 40,
                            "width": 120,
                            "height": 48
                        },
                        "styles": {
                            "color": "#FFFFFF",
                            "fontSize": "text-2xl",
                            "fontWeight": "bold"
                        }
                    }
                ]
            }
        ],
        "colorPalette": {
            "primaryBlue": "#2F80ED",
            "white": "#FFFFFF",
            "darkGray": "#333333"
        },
        "typography": {
            "title": {
                "size": "text-2xl",
                "weight": "bold"
            }
        }
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Annotation template created: {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare dataset for training")
    parser.add_argument("--create_structure", action="store_true", help="Create dataset directory structure")
    parser.add_argument("--split", action="store_true", help="Split existing dataset")
    parser.add_argument("--images_dir", type=str, help="Images directory for splitting")
    parser.add_argument("--annotations_dir", type=str, help="Annotations directory for splitting")
    parser.add_argument("--output_dir", type=str, default="./data", help="Output directory")
    parser.add_argument("--template", action="store_true", help="Create annotation template")
    
    args = parser.parse_args()
    
    if args.create_structure:
        create_dataset_structure(args.output_dir)
    
    if args.split:
        if not args.images_dir or not args.annotations_dir:
            print("Error: --images_dir and --annotations_dir required for splitting")
        else:
            split_dataset(args.images_dir, args.annotations_dir, args.output_dir)
    
    if args.template:
        create_annotation_template()

