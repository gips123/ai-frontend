"""
Training script for Vision-to-Layout model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from pathlib import Path
from typing import Dict, Any, Optional
import os

from ..models.vision_model import VisionToLayoutModel, create_model
from ..dataset.ui_dataset import create_dataloader


class VisionToLayoutTrainer:
    """
    Trainer class for vision-to-layout model.
    """
    
    def __init__(
        self,
        model: VisionToLayoutModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training dataloader
            val_loader: Validation dataloader (optional)
            device: Device to train on
            learning_rate: Learning rate
            weight_decay: Weight decay for optimizer
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Loss functions
        self.component_loss_fn = nn.MSELoss()
        self.color_loss_fn = nn.MSELoss()
        self.typography_loss_fn = nn.MSELoss()
        self.layout_loss_fn = nn.MSELoss()
        
        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "component_loss": [],
            "color_loss": [],
            "typography_loss": [],
            "layout_loss": []
        }
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        component_loss_total = 0.0
        color_loss_total = 0.0
        typography_loss_total = 0.0
        layout_loss_total = 0.0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            images = batch["image"].to(self.device)
            target_components = batch["components"].to(self.device)
            target_colors = batch["colors"].to(self.device)
            target_typography = batch["typography"].to(self.device)
            target_layout = batch["layout"].to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            
            # Reshape target components to match model output [B, 50, 8] -> [B, 400]
            batch_size = target_components.size(0)
            target_components_flat = target_components.view(batch_size, -1)  # [B, 50*8] = [B, 400]
            
            # Calculate losses
            comp_loss = self.component_loss_fn(outputs["components"], target_components_flat)
            color_loss = self.color_loss_fn(outputs["colors"], target_colors)
            typo_loss = self.typography_loss_fn(outputs["typography"], target_typography)
            layout_loss = self.layout_loss_fn(outputs["layout"], target_layout)
            
            # Combined loss
            loss = comp_loss + color_loss + typo_loss + layout_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            component_loss_total += comp_loss.item()
            color_loss_total += color_loss.item()
            typography_loss_total += typo_loss.item()
            layout_loss_total += layout_loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "comp": f"{comp_loss.item():.4f}",
                "color": f"{color_loss.item():.4f}"
            })
        
        # Average losses
        num_batches = len(self.train_loader)
        avg_loss = total_loss / num_batches
        avg_comp_loss = component_loss_total / num_batches
        avg_color_loss = color_loss_total / num_batches
        avg_typo_loss = typography_loss_total / num_batches
        avg_layout_loss = layout_loss_total / num_batches
        
        return {
            "loss": avg_loss,
            "component_loss": avg_comp_loss,
            "color_loss": avg_color_loss,
            "typography_loss": avg_typo_loss,
            "layout_loss": avg_layout_loss
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate model"""
        if self.val_loader is None:
            return {}
        
        # Check if validation loader has data
        if len(self.val_loader) == 0:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        component_loss_total = 0.0
        color_loss_total = 0.0
        typography_loss_total = 0.0
        layout_loss_total = 0.0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                images = batch["image"].to(self.device)
                target_components = batch["components"].to(self.device)
                target_colors = batch["colors"].to(self.device)
                target_typography = batch["typography"].to(self.device)
                target_layout = batch["layout"].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Reshape target components to match model output [B, 50, 8] -> [B, 400]
                batch_size = target_components.size(0)
                target_components_flat = target_components.view(batch_size, -1)  # [B, 50*8] = [B, 400]
                
                # Calculate losses
                comp_loss = self.component_loss_fn(outputs["components"], target_components_flat)
                color_loss = self.color_loss_fn(outputs["colors"], target_colors)
                typo_loss = self.typography_loss_fn(outputs["typography"], target_typography)
                layout_loss = self.layout_loss_fn(outputs["layout"], target_layout)
                
                loss = comp_loss + color_loss + typo_loss + layout_loss
                
                total_loss += loss.item()
                component_loss_total += comp_loss.item()
                color_loss_total += color_loss.item()
                typography_loss_total += typo_loss.item()
                layout_loss_total += layout_loss.item()
        
        num_batches = len(self.val_loader)
        if num_batches == 0:
            return {}
        
        return {
            "loss": total_loss / num_batches,
            "component_loss": component_loss_total / num_batches,
            "color_loss": color_loss_total / num_batches,
            "typography_loss": typography_loss_total / num_batches,
            "layout_loss": layout_loss_total / num_batches
        }
    
    def train(
        self,
        num_epochs: int,
        save_dir: str = "./checkpoints",
        save_every: int = 5,
        resume_from: Optional[str] = None
    ):
        """
        Train model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
            save_dir: Directory to save checkpoints
            save_every: Save checkpoint every N epochs
            resume_from: Path to checkpoint to resume from
        """
        # Resume from checkpoint if provided
        start_epoch = 0
        if resume_from and os.path.exists(resume_from):
            print(f"Resuming from checkpoint: {resume_from}")
            checkpoint = torch.load(resume_from, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            self.history = checkpoint.get("history", self.history)
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        best_val_loss = float('inf')
        
        print(f"Starting training for {num_epochs} epochs on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(start_epoch, num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_metrics = self.train_epoch()
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["component_loss"].append(train_metrics["component_loss"])
            self.history["color_loss"].append(train_metrics["color_loss"])
            self.history["typography_loss"].append(train_metrics["typography_loss"])
            self.history["layout_loss"].append(train_metrics["layout_loss"])
            
            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Component: {train_metrics['component_loss']:.4f}")
            print(f"  Color: {train_metrics['color_loss']:.4f}")
            print(f"  Typography: {train_metrics['typography_loss']:.4f}")
            print(f"  Layout: {train_metrics['layout_loss']:.4f}")
            
            # Validate
            if self.val_loader is not None and len(self.val_loader) > 0:
                val_metrics = self.validate()
                if val_metrics:  # Check if validation returned results
                    self.history["val_loss"].append(val_metrics["loss"])
                    
                    print(f"Val Loss: {val_metrics['loss']:.4f}")
                    
                    # Update learning rate
                    old_lr = self.optimizer.param_groups[0]['lr']
                    self.scheduler.step(val_metrics["loss"])
                    new_lr = self.optimizer.param_groups[0]['lr']
                    if new_lr < old_lr:
                        print(f"📉 Learning rate reduced: {old_lr:.2e} → {new_lr:.2e}")
                    
                    # Save best model
                    if val_metrics["loss"] < best_val_loss:
                        best_val_loss = val_metrics["loss"]
                        self.save_checkpoint(save_path / "best_model.pt", epoch, val_metrics["loss"])
                        print(f"✅ Saved best model (val_loss: {best_val_loss:.4f})")
                else:
                    print("⚠️  No validation data, skipping validation")
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(save_path / f"checkpoint_epoch_{epoch + 1}.pt", epoch)
                print(f"💾 Saved checkpoint at epoch {epoch + 1}")
        
        # Save final model
        self.save_checkpoint(save_path / "final_model.pt", num_epochs - 1)
        print(f"\n✅ Training completed! Final model saved to {save_path / 'final_model.pt'}")
        
        # Save training history
        with open(save_path / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)
    
    def save_checkpoint(self, path: Path, epoch: int, val_loss: Optional[float] = None):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history
        }
        if val_loss is not None:
            checkpoint["val_loss"] = val_loss
        
        torch.save(checkpoint, path)

