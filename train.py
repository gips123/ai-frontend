"""
Main training script for Vision-to-Layout model
"""
import argparse
import torch
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.vision_model import create_model
from src.dataset.ui_dataset import create_dataloader
from src.training.trainer import VisionToLayoutTrainer
import config


def main():
    parser = argparse.ArgumentParser(description="Train Vision-to-Layout Model")
    
    # Data arguments
    parser.add_argument("--data_dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--train_split", type=str, default="train", help="Train split name")
    parser.add_argument("--val_split", type=str, default="val", help="Validation split name")
    
    # Model arguments
    parser.add_argument("--backbone", type=str, default="resnet50", help="Backbone name")
    parser.add_argument("--hidden_size", type=int, default=512, help="Hidden size")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained backbone")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--image_size", type=int, nargs=2, default=[512, 512], help="Image size [H, W]")
    parser.add_argument("--augment", action="store_true", help="Use data augmentation")
    
    # Checkpoint arguments
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Checkpoint save directory")
    parser.add_argument("--save_every", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--resume_from", type=str, default=None, help="Resume from checkpoint")
    
    # Device arguments
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")
    
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print("=" * 60)
    print("Vision-to-Layout Model Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Backbone: {args.backbone}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print("=" * 60)
    
    # Create model
    print("\n📦 Creating model...")
    model = create_model(
        backbone=args.backbone,
        hidden_size=args.hidden_size,
        pretrained=args.pretrained
    )
    print(f"✅ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create dataloaders
    print("\n📊 Creating dataloaders...")
    
    # Determine train data directory
    train_data_dir = Path(args.data_dir) / args.train_split
    if not train_data_dir.exists():
        # Try direct path
        train_data_dir = Path(args.data_dir)
    
    train_loader = create_dataloader(
        data_dir=str(train_data_dir),
        batch_size=args.batch_size,
        image_size=tuple(args.image_size),
        augment=args.augment,
        split=args.train_split,
        num_workers=args.num_workers
    )
    
    if len(train_loader.dataset) == 0:
        print("\n❌ ERROR: No training samples found!")
        print(f"   Expected directory: {train_data_dir}")
        print(f"   Expected structure:")
        print(f"     {train_data_dir}/images/")
        print(f"     {train_data_dir}/annotations/")
        print("\n   Please ensure:")
        print("   1. Images are in: data/train/images/")
        print("   2. Annotations are in: data/train/annotations/")
        print("   3. Annotation filenames match image filenames (e.g., image1.png → image1.json)")
        sys.exit(1)
    
    val_loader = None
    val_data_dir = Path(args.data_dir) / args.val_split
    if val_data_dir.exists():
        val_loader = create_dataloader(
            data_dir=str(val_data_dir),
            batch_size=args.batch_size,
            image_size=tuple(args.image_size),
            augment=False,
            split=args.val_split,
            num_workers=args.num_workers
        )
        if len(val_loader.dataset) > 0:
            print(f"✅ Validation loader created with {len(val_loader.dataset)} samples")
        else:
            print("⚠️  Validation directory exists but no samples found")
    else:
        print("⚠️  Validation directory not found, skipping validation")
    
    print(f"✅ Training loader created with {len(train_loader.dataset)} samples")
    
    # Create trainer
    print("\n🚀 Initializing trainer...")
    trainer = VisionToLayoutTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Train
    print("\n🎯 Starting training...")
    trainer.train(
        num_epochs=args.epochs,
        save_dir=args.save_dir,
        save_every=args.save_every,
        resume_from=args.resume_from
    )
    
    print("\n✅ Training completed!")


if __name__ == "__main__":
    main()

