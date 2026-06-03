# Image Classifier 🖼️

Lightweight image classification with transfer learning. Supports fine-tuning pretrained models on custom datasets with minimal configuration.

## Features

- Transfer learning from ResNet/EfficientNet backbones
- Custom dataset support via folder structure
- Mixed precision training for speed
- Export to ONNX format
- Real-time inference API

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python train.py --data ./my_dataset --epochs 10
python classifier.py --image test.jpg --model best.pth
```

## Dataset Structure

```
my_dataset/
├── train/
│   ├── cats/
│   │   ├── img001.jpg
│   └── dogs/
│       ├── img002.jpg
└── val/
    ├── cats/
    └── dogs/
```

## GPU Requirements

| Component | GPU | VRAM | Notes |
|-----------|-----|------|-------|
| Training | CUDA | 4GB+ | ResNet-50 default |
| Inference | CUDA/CPU | 1GB+ | Optimized for speed |
