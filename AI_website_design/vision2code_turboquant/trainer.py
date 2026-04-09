"""
Training pipeline for Vision-to-Code model with TurboQuant optimization.

Implements:
- Gradient accumulation for effective large batch training
- Mixed precision training with Torch AMP
- Dynamic learning rate scheduling (Warmup + Cosine decay)
- Memory optimization techniques for limited VRAM
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers.optimization import get_linear_schedule_with_warmup
import math
from typing import Dict, Optional, Callable
from tqdm import tqdm
import logging

from .model import ImageToCodeTransformer


class Trainer:
    """Main training class for the Vision-to-Code model."""
    
    def __init__(
        self,
        model: ImageToCodeTransformer,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        learning_rate: float = 5e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        total_steps: int = 10000,
        gradient_accumulation_steps: int = 4,
        max_grad_norm: float = 1.0,
        fp16: bool = True,
        save_dir: str = "./checkpoints",
        log_interval: int = 100
    ):
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.save_dir = save_dir
        self.log_interval = log_interval
        
        # Optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Mixed precision training
        self.fp16 = fp16
        if fp16:
            self.scaler = torch.cuda.amp.GradScaler()
        
        # Tracking metrics
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        # Initialize progress bar
        pbar = tqdm(self.train_dataloader, desc="Training")
        
        for batch_idx, batch in enumerate(pbar):
            # Extract inputs and targets
            images = batch["images"].to(self.device)
            targets = batch["targets"].to(self.device)
            
            # Shift targets for teacher forcing (input and target are offset by 1)
            tgt_input = targets[:, :-1]  # All except last
            tgt_output = targets[:, 1:]  # All except first
            
            # Forward pass with mixed precision
            if self.fp16:
                with torch.cuda.amp.autocast():
                    logits = self.model(images, tgt_input)
                    loss = nn.CrossEntropyLoss(ignore_index=-100)(logits.view(-1, logits.size(-1)), 
                                                                 tgt_output.contiguous().view(-1))
            else:
                logits = self.model(images, tgt_input)
                loss = nn.CrossEntropyLoss(ignore_index=-100)(logits.view(-1, logits.size(-1)), 
                                                             tgt_output.contiguous().view(-1))
            
            # Normalize loss to account for gradient accumulation
            loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            if self.fp16:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Accumulate loss
            total_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1
            
            # Update weights every gradient_accumulation_steps
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.fp16:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    
                    # Update weights
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                
                # Update learning rate
                self.scheduler.step()
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Log metrics
                if self.global_step % self.log_interval == 0:
                    current_lr = self.scheduler.get_last_lr()[0]
                    avg_loss = total_loss / num_batches
                    self.logger.info(f"Step {self.global_step}: Loss = {avg_loss:.4f}, LR = {current_lr:.2e}")
                
                self.global_step += 1
        
        # Handle remaining gradients if batches don't divide evenly
        if len(self.train_dataloader) % self.gradient_accumulation_steps != 0:
            if self.fp16:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            self.scheduler.step()
            self.optimizer.zero_grad()
        
        return {"train_loss": total_loss / num_batches}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        if self.val_dataloader is None:
            return {}
            
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validating"):
                images = batch["images"].to(self.device)
                targets = batch["targets"].to(self.device)
                
                # Shift targets
                tgt_input = targets[:, :-1]
                tgt_output = targets[:, 1:]
                
                # Forward pass
                if self.fp16:
                    with torch.cuda.amp.autocast():
                        logits = self.model(images, tgt_input)
                        loss = nn.CrossEntropyLoss(ignore_index=-100)(logits.view(-1, logits.size(-1)), 
                                                                     tgt_output.contiguous().view(-1))
                else:
                    logits = self.model(images, tgt_input)
                    loss = nn.CrossEntropyLoss(ignore_index=-100)(logits.view(-1, logits.size(-1)), 
                                                                 tgt_output.contiguous().view(-1))
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {"val_loss": avg_loss}
    
    def train(
        self,
        epochs: int,
        validate_every: int = 1,
        save_best_only: bool = True,
        early_stopping_patience: Optional[int] = None
    ) -> Dict[str, list]:
        """Main training loop."""
        train_losses = []
        val_losses = []
        
        no_improve_count = 0
        
        for epoch in range(epochs):
            self.logger.info(f"Epoch {epoch + 1}/{epochs}")
            
            # Train one epoch
            train_metrics = self.train_epoch()
            train_losses.append(train_metrics["train_loss"])
            
            # Validate if needed
            if self.val_dataloader is not None and (epoch + 1) % validate_every == 0:
                val_metrics = self.validate()
                val_losses.append(val_metrics["val_loss"])
                
                self.logger.info(f"Validation Loss: {val_metrics['val_loss']:.4f}")
                
                # Save best model
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    if save_best_only:
                        self.save_checkpoint("best_model.pt")
                    no_improve_count = 0
                else:
                    no_improve_count += 1
            
            # Early stopping
            if early_stopping_patience and no_improve_count >= early_stopping_patience:
                self.logger.info(f"Early stopping triggered after {early_stopping_patience} epochs without improvement")
                break
        
        # Save final model
        self.save_checkpoint("final_model.pt")
        
        return {"train_losses": train_losses, "val_losses": val_losses}
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        import os
        os.makedirs(self.save_dir, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss
        }
        
        if hasattr(self, 'scaler'):
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, f"{self.save_dir}/{filename}")
        self.logger.info(f"Checkpoint saved to {self.save_dir}/{filename}")
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        checkpoint = torch.load(f"{self.save_dir}/{filename}", map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        if hasattr(self, 'scaler') and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.logger.info(f"Checkpoint loaded from {self.save_dir}/{filename}")


def setup_gradient_checkpointing(model: ImageToCodeTransformer):
    """Enable gradient checkpointing to reduce memory usage."""
    # Only enable for transformer blocks to reduce memory
    def enable_checkpointing(module):
        if isinstance(module, torch.nn.modules.container.ModuleList):
            for block in module:
                if hasattr(block, '_forward_module'):  # For TurboTransformerBlock
                    # Apply activation checkpointing
                    from torch.utils.checkpoint import checkpoint
                    original_forward = block.forward
                    
                    def checkpointed_forward(*args, **kwargs):
                        return checkpoint(original_forward, *args, use_reentrant=False, **kwargs)
                    
                    block.forward = checkpointed_forward
    
    # Apply to encoder and decoder blocks
    if hasattr(model.encoder, 'blocks'):
        enable_checkpointing(model.encoder.blocks)
    
    if hasattr(model.decoder, 'blocks'):
        for block_dict in model.decoder.blocks:
            # Apply to each component in the decoder block
            original_forward = block_dict['self_attn'].forward
            def checkpointed_attn_forward(*args, **kwargs):
                return checkpoint(original_forward, *args, use_reentrant=False, **kwargs)
            block_dict['self_attn'].forward = checkpointed_attn_forward