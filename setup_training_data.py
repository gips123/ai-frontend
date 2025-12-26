"""
Script helper untuk setup data training
Copy data dari test ke train untuk testing, atau validate struktur data
"""
import shutil
from pathlib import Path
import json


def copy_test_to_train():
    """Copy data dari test ke train untuk testing"""
    test_dir = Path("data/test")
    train_dir = Path("data/train")
    
    if not test_dir.exists():
        print("❌ data/test/ tidak ditemukan")
        return False
    
    # Copy images
    test_images = test_dir / "images"
    train_images = train_dir / "images"
    train_images.mkdir(parents=True, exist_ok=True)
    
    if test_images.exists():
        for img_file in test_images.glob("*.png"):
            dst = train_images / img_file.name
            shutil.copy2(img_file, dst)
            print(f"✅ Copied: {img_file.name}")
    
    # Copy annotations
    test_annotations = test_dir / "annotations"
    train_annotations = train_dir / "annotations"
    train_annotations.mkdir(parents=True, exist_ok=True)
    
    if test_annotations.exists():
        for ann_file in test_annotations.glob("*.json"):
            # Check if annotation is valid
            try:
                with open(ann_file, 'r') as f:
                    content = f.read().strip()
                    if not content or content == '{}':
                        print(f"⚠️  Skipping empty annotation: {ann_file.name}")
                        # Create basic annotation
                        create_basic_annotation(train_annotations / ann_file.name, ann_file.stem)
                    else:
                        dst = train_annotations / ann_file.name
                        shutil.copy2(ann_file, dst)
                        print(f"✅ Copied: {ann_file.name}")
            except Exception as e:
                print(f"⚠️  Error reading {ann_file.name}: {e}")
                create_basic_annotation(train_annotations / ann_file.name, ann_file.stem)
    
    print("\n✅ Data copied to data/train/")
    return True


def create_basic_annotation(ann_path: Path, image_name: str):
    """Create basic annotation template"""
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
                "components": []
            },
            {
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
                "components": []
            }
        ],
        "colorPalette": {
            "primary": "#2F80ED",
            "white": "#FFFFFF"
        },
        "typography": {
            "title": {
                "size": "text-2xl",
                "weight": "bold"
            }
        }
    }
    
    with open(ann_path, 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=2, ensure_ascii=False)
    print(f"✅ Created basic annotation: {ann_path.name}")


def validate_data_structure():
    """Validate data structure"""
    train_dir = Path("data/train")
    
    if not train_dir.exists():
        print("❌ data/train/ tidak ditemukan")
        print("   Run: python prepare_dataset.py --create_structure")
        return False
    
    images_dir = train_dir / "images"
    annotations_dir = train_dir / "annotations"
    
    if not images_dir.exists():
        print("❌ data/train/images/ tidak ditemukan")
        return False
    
    if not annotations_dir.exists():
        print("❌ data/train/annotations/ tidak ditemukan")
        return False
    
    # Count files
    images = list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg"))
    annotations = list(annotations_dir.glob("*.json"))
    
    print(f"\n📊 Data Structure:")
    print(f"   Images: {len(images)}")
    print(f"   Annotations: {len(annotations)}")
    
    # Check matches
    image_names = {img.stem for img in images}
    ann_names = {ann.stem for ann in annotations}
    
    missing_annotations = image_names - ann_names
    missing_images = ann_names - image_names
    
    if missing_annotations:
        print(f"\n⚠️  Missing annotations for {len(missing_annotations)} images:")
        for name in list(missing_annotations)[:5]:
            print(f"   - {name}")
        if len(missing_annotations) > 5:
            print(f"   ... and {len(missing_annotations) - 5} more")
    
    if missing_images:
        print(f"\n⚠️  Missing images for {len(missing_images)} annotations:")
        for name in list(missing_images)[:5]:
            print(f"   - {name}")
    
    if not missing_annotations and not missing_images and len(images) > 0:
        print("\n✅ Data structure is valid!")
        return True
    elif len(images) == 0:
        print("\n⚠️  No images found in data/train/images/")
        print("   Please add images to start training")
        return False
    else:
        print("\n⚠️  Data structure has issues (see above)")
        return False


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "copy":
        print("📋 Copying test data to train...")
        copy_test_to_train()
    elif len(sys.argv) > 1 and sys.argv[1] == "validate":
        validate_data_structure()
    else:
        print("📋 Setup Training Data Helper")
        print("=" * 50)
        print("\nOptions:")
        print("  python setup_training_data.py copy      - Copy test data to train")
        print("  python setup_training_data.py validate  - Validate data structure")
        print("\nOr run both:")
        print("  python setup_training_data.py copy && python setup_training_data.py validate")

