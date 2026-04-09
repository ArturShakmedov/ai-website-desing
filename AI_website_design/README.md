# Vision-to-Code Transformer with TurboQuant Optimization

## Overview
This repository implements a Vision-to-Code model that transforms screenshots of UI designs into corresponding HTML/CSS code. The model uses a custom TurboQuant architecture optimized for training on limited VRAM (RTX 3060 Laptop with 6GB VRAM).

## Architecture Highlights
- **Vision Transformer Encoder**: Processes image patches into embeddings
- **Transformer Decoder**: Generates code tokens with cross-attention to vision features
- **TurboQuant**: Custom quantization algorithm for memory-efficient training
- **Gradient Checkpointing**: Memory savings during backpropagation
- **Mixed Precision Training**: 4-bit/8-bit mixed precision for reduced memory usage
- **DeepSpeed ZeRO-3**: CPU offloading for large models

## Key Features
- Optimized for 6GB VRAM training
- Synthetic data generation pipeline
- Dynamic quantization for inference
- End-to-end trainable architecture

## Installation
```bash
pip install -e .
```

## Training
```bash
python train.py --config configs/default.yaml
```

## Architecture Details

### TurboQuant Algorithm
TurboQuant implements dynamic weight quantization and KV-cache optimization to significantly reduce memory usage while maintaining gradient accuracy. The algorithm performs:

1. Dynamic quantization of weights during forward pass
2. Quantization-aware backpropagation
3. KV-cache optimization for attention mechanisms

### Model Components
- Vision Encoder: ViT with custom patch sizes
- Code Decoder: Transformer decoder with cross-attention
- Integration Layer: Fused vision-text representations