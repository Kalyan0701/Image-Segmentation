# DeepLabV3 Semantic Segmentation for Indoor Object Detection

Semantic segmentation pipeline for detecting **sanitizer dispensers** and **switches** in indoor environments using DeepLabV3 with a ResNet-101 backbone. The model achieves **98.41% validation accuracy** after fine-tuning with data augmentation and regularization.

## Overview

This project implements a complete semantic segmentation pipeline — from data collection and annotation to model training and evaluation. The model performs pixel-wise classification into three classes: background, sanitizer, and switch.

| Stage | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|-----------|-----------|----------|---------|
| Baseline (no training) | 1.2599 | 11.55% | 1.2651 | 9.93% |
| After fine-tuning | 0.0599 | 97.98% | 0.0496 | **98.41%** |

## Architecture

The model is based on **DeepLab v3+** with a ResNet-101 encoder pretrained on ImageNet. Key architectural components include:

- **Atrous Convolution** — Enlarges the receptive field without downsampling by inserting dilation rates (2 and 4) into the last residual blocks, preserving spatial resolution at output stride 16.
- **Atrous Spatial Pyramid Pooling (ASPP)** — Probes features at multiple scales in parallel using a 1×1 convolution, three dilated 3×3 convolutions, and image-level pooling, enabling recognition of objects at varying sizes.
- **Depthwise Separable Convolutions** — Replaces standard 3×3 convolutions with depthwise + pointwise factorization to reduce computational cost while maintaining multi-scale benefits.
- **Lightweight Decoder** — Fuses upsampled ASPP features with low-level encoder features (from conv2 block), refining object boundaries through two successive 3×3 convolutions before final upsampling.

## Dataset

Images were captured using a smartphone camera across several campus buildings under diverse indoor lighting conditions. Each image was annotated using **LabelMe v5.1.1** with precise polygons around target objects. Masks were generated using `labelme_json_to_dataset`.

```
data/
├── images/     # Original JPEG images
└── masks/      # Pixel-wise label.png masks
```

**Split:** 80% training / 10% validation / 10% test (fixed random seed)

**Classes:** 0 — Background, 1 — Sanitizer, 2 — Switch

**Link to dataset:** <!-- Add your dataset link here -->

## Training Details

- **Optimizer:** Adam (lr = 5×10⁻⁴, weight decay = 5×10⁻⁵)
- **Loss:** Pixel-wise cross-entropy
- **Epochs:** Up to 100 with early stopping (patience = 3)
- **Image size:** 256×256
- **Batch size:** 16
- **Augmentation:** Random flips, rotations, randomized cropping
- **Normalization:** ImageNet statistics

## Results

The model improved from near-random baseline performance (~10% accuracy) to over 98% accuracy on both training and validation sets. Early stopping triggered after a few non-improving epochs, indicating effective learning without overfitting.

## Requirements

```
torch
torchvision
labelme
numpy
matplotlib
```

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{yourcitation2025,
  title={DeepLabV3 Semantic Segmentation for Indoor Object Detection},
  author={Your Name},
  year={2025}
}
```

## References

Chen, L. C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-decoder with atrous separable convolution for semantic image segmentation. *Proceedings of the European Conference on Computer Vision (ECCV)*, 801–818.
