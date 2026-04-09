"""
Main training script for Vision-to-Code model with TurboQuant optimization.
"""
import torch
import argparse
from torch.utils.data import DataLoader

from vision2code_turboquant.model import ImageToCodeTransformer
from vision2code_turboquant.trainer import Trainer, setup_gradient_checkpointing
from vision2code_turboquant.data_pipeline import create_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description='Train Vision-to-Code Transformer with TurboQuant')
    parser.add_argument('--img_size', type=int, default=224, help='Input image size')
    parser.add_argument('--patch_size', type=int, default=16, help='Patch size for ViT')
    parser.add_argument('--encoder_embed_dim', type=int, default=384, help='Encoder embedding dimension')
    parser.add_argument('--decoder_embed_dim', type=int, default=384, help='Decoder embedding dimension')
    parser.add_argument('--encoder_depth', type=int, default=6, help='Number of encoder layers')
    parser.add_argument('--decoder_depth', type=int, default=6, help='Number of decoder layers')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--vocab_size', type=int, default=10000, help='Vocabulary size')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--warmup_steps', type=int, default=1000, help='Warmup steps')
    parser.add_argument('--total_steps', type=int, default=10000, help='Total training steps')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--fp16', action='store_true', help='Use FP16 training')
    parser.add_argument('--checkpoint_path', type=str, default=None, help='Path to checkpoint to load')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', 
                       help='Device to train on')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print(f"Training configuration:")
    print(f"  Device: {args.device}")
    print(f"  Model: ViT-{args.encoder_depth}x{args.encoder_embed_dim} -> Transformer-{args.decoder_depth}x{args.decoder_embed_dim}")
    print(f"  Batch size: {args.batch_size}, Grad accum: {args.gradient_accumulation_steps}")
    print(f"  Total effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    
    # Create model
    print("Creating model...")
    model = ImageToCodeTransformer(
        img_size=args.img_size,
        patch_size=args.patch_size,
        encoder_embed_dim=args.encoder_embed_dim,
        decoder_embed_dim=args.decoder_embed_dim,
        encoder_depth=args.encoder_depth,
        decoder_depth=args.decoder_depth,
        num_heads=args.num_heads,
        vocab_size=args.vocab_size,
        bits=8  # Use 8-bit TurboQuant
    )
    
    # Enable gradient checkpointing to save memory
    print("Setting up gradient checkpointing...")
    setup_gradient_checkpointing(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_dataloaders(
        train_size=2000,  # Smaller for testing
        val_size=500,
        batch_size=args.batch_size,
        img_size=args.img_size
    )
    
    # Create trainer
    print("Setting up trainer...")
    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        device=args.device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=args.fp16,
        save_dir=args.save_dir
    )
    
    # Load checkpoint if specified
    if args.checkpoint_path:
        trainer.load_checkpoint(args.checkpoint_path)
    
    # Train the model
    print("Starting training...")
    results = trainer.train(
        epochs=args.epochs,
        validate_every=1,
        save_best_only=True,
        early_stopping_patience=3
    )
    
    print("Training completed!")
    print(f"Final results: {results}")


if __name__ == "__main__":
    main()