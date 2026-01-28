# MobileNetV2 Human Detection with Quantization-Aware Training

Binary human detection system using MobileNetV2 with Quantization-Aware Training (QAT) for efficient edge deployment.

## Features

- Binary classification (human/no_human) using pre-trained MobileNetV2
- Transfer learning with two-stage training (frozen backbone → full fine-tuning)
- Quantization-Aware Training (QAT) for INT8 model
- Support for both FP32 and quantized INT8 inference
- Comprehensive evaluation metrics and visualization
- Model export to TorchScript and ONNX formats
- 4x model size reduction with minimal accuracy loss
- 2-4x inference speedup on CPU

## Requirements

- Python 3.7+
- PyTorch 1.10.0
- CUDA (optional, for GPU training)

## Installation

1. Clone or download this repository

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Preparation

Organize your dataset in the following structure:

```
data/
├── train/
│   ├── human/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── no_human/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
├── val/
│   ├── human/
│   └── no_human/
└── test/
    ├── human/
    └── no_human/
```

## Training

### Stage 1: Train FP32 Baseline Model

Train the baseline FP32 model with transfer learning:

```bash
python train.py \
    --data_dir data \
    --epochs 30 \
    --batch_size 32 \
    --lr 0.001 \
    --save_dir checkpoints
```

**Training Strategy:**
- First 5 epochs: Only train classifier (backbone frozen)
- Remaining epochs: Fine-tune entire network
- Learning rate reduced automatically after backbone unfreezes
- Early stopping with patience of 10 epochs
- Best model saved based on validation accuracy

**Available Arguments:**
- `--data_dir`: Directory containing train/val/test folders (default: 'data')
- `--epochs`: Number of training epochs (default: 30)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 1e-3)
- `--weight_decay`: Weight decay (default: 1e-4)
- `--step_size`: Scheduler step size (default: 10)
- `--gamma`: Scheduler gamma (default: 0.1)
- `--num_workers`: Number of data loading workers (default: 4)
- `--patience`: Early stopping patience (default: 10)
- `--save_dir`: Directory to save checkpoints (default: 'checkpoints')
- `--use_class_weights`: Use class weights for imbalanced datasets

### Stage 2: Quantization-Aware Training

Apply QAT to create INT8 quantized model:

```bash
python train_qat.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir data \
    --epochs 10 \
    --lr 0.00001 \
    --backend fbgemm \
    --save_dir checkpoints
```

**QAT Process:**
1. Loads pre-trained FP32 model
2. Fuses Conv-BatchNorm-ReLU modules
3. Trains with fake quantization (simulates INT8)
4. Converts to fully quantized INT8 model
5. Compares FP32 vs INT8 performance

**Available Arguments:**
- `--checkpoint`: Path to pre-trained FP32 model (required)
- `--data_dir`: Directory containing data (default: 'data')
- `--epochs`: Number of QAT epochs (default: 10)
- `--lr`: QAT learning rate (default: 1e-5)
- `--batch_size`: Batch size (default: 32)
- `--backend`: Quantization backend ('fbgemm' for x86, 'qnnpack' for ARM)
- `--cpu`: Force CPU usage even if GPU available
- `--save_dir`: Directory to save quantized model (default: 'checkpoints')
- `--output_name`: Output filename (default: 'quantized_model.pth')

## Evaluation

Evaluate model performance on test set:

### FP32 Model Evaluation

```bash
python evaluate.py \
    --model checkpoints/best_model.pth \
    --data_dir data \
    --output_dir results
```

### INT8 Quantized Model Evaluation

```bash
python evaluate.py \
    --model checkpoints/quantized_model.pth \
    --data_dir data \
    --quantized \
    --output_dir results
```

**Metrics Calculated:**
- Accuracy
- Precision, Recall, F1-Score (per class and macro)
- Confusion Matrix (normalized and unnormalized)
- ROC-AUC Score
- Inference speed (ms per image)
- Model size (MB)

**Outputs:**
- `evaluation_report.json`: Complete metrics in JSON format
- `confusion_matrix.png`: Confusion matrix visualization
- `confusion_matrix_normalized.png`: Normalized confusion matrix
- `roc_curve.png`: ROC curve plot

**Available Arguments:**
- `--model`: Path to model checkpoint (required)
- `--quantized`: Flag for quantized model
- `--data_dir`: Directory containing test data (default: 'data')
- `--batch_size`: Batch size (default: 32)
- `--num_workers`: Number of workers (default: 4)
- `--benchmark_iterations`: Iterations for speed benchmark (default: 100)
- `--output_dir`: Directory to save results (default: 'results')

## Inference

### Single Image Inference

```bash
# FP32 model
python inference.py \
    --model checkpoints/best_model.pth \
    --image path/to/image.jpg

# INT8 quantized model
python inference.py \
    --model checkpoints/quantized_model.pth \
    --image path/to/image.jpg \
    --quantized
```

### Batch Inference

```bash
python inference.py \
    --model checkpoints/quantized_model.pth \
    --batch path/to/images/ \
    --quantized \
    --output_dir predictions
```

**Available Arguments:**
- `--model`: Path to model checkpoint (required)
- `--quantized`: Flag for quantized model
- `--image`: Path to single image
- `--batch`: Directory containing images for batch inference
- `--class_names`: Comma-separated class names (default: 'no_human,human')
- `--output_dir`: Directory to save predictions

## Model Export

Export models for deployment in different formats:

### Export to TorchScript

```bash
python export_model.py \
    --model checkpoints/quantized_model.pth \
    --quantized \
    --format torchscript \
    --output models/quantized_model.pt \
    --validate
```

### Export to ONNX

```bash
python export_model.py \
    --model checkpoints/quantized_model.pth \
    --quantized \
    --format onnx \
    --output models/quantized_model.onnx \
    --validate
```

### Export to Both Formats

```bash
python export_model.py \
    --model checkpoints/quantized_model.pth \
    --quantized \
    --format both \
    --output models/quantized_model \
    --validate
```

**Available Arguments:**
- `--model`: Path to model checkpoint (required)
- `--quantized`: Flag for quantized model
- `--format`: Export format ('torchscript', 'onnx', 'both')
- `--output`: Output path for exported model (required)
- `--input_size`: Input image size (default: 224)
- `--validate`: Validate exported model against original

## Project Structure

```
W3D2/
├── models/
│   ├── __init__.py
│   ├── mobilenetv2.py              # Binary classifier model
│   └── quantized_mobilenetv2.py    # QAT-ready wrapper
├── utils/
│   ├── __init__.py
│   ├── dataset.py                  # Dataset loading utilities
│   ├── transforms.py               # Data augmentation
│   └── metrics.py                  # Evaluation metrics
├── quantization/
│   ├── __init__.py
│   └── qat_trainer.py              # QAT training logic
├── configs/
│   ├── __init__.py
│   ├── model_config.py             # Model hyperparameters
│   └── train_config.py             # Training configurations
├── train.py                        # FP32 model training
├── train_qat.py                    # QAT training
├── evaluate.py                     # Model evaluation
├── inference.py                    # Inference script
├── export_model.py                 # Export to TorchScript/ONNX
├── requirements.txt                # Dependencies
└── README.md                       # Documentation
```

## Expected Performance

### Model Size
- **FP32 Model:** ~14 MB
- **INT8 Quantized:** ~3.5 MB (4x reduction)

### Accuracy
- **FP32 Baseline:** 95%+ on binary classification
- **QAT INT8:** 94-95% (minimal degradation, <1% drop)

### Inference Speed (CPU)
- **INT8:** ~5-10ms per image
- **FP32:** ~20-40ms per image
- **Speedup:** 2-4x faster with INT8

### Training Time
- **FP32 Training:** 30 epochs (~2-4 hours on GPU)
- **QAT Training:** 10 epochs (~30-60 minutes on GPU)

## Configuration

### Model Configuration (`configs/model_config.py`)

```python
MODEL_CONFIG = {
    'architecture': 'mobilenetv2',
    'num_classes': 2,
    'pretrained': True,
    'input_size': 224,
    'dropout': 0.2,
    'freeze_backbone_epochs': 5,
}

QUANTIZATION_CONFIG = {
    'backend': 'fbgemm',  # 'qnnpack' for ARM
    'qat_epochs': 10,
    'qat_learning_rate': 1e-5,
    'observer': 'minmax',
}
```

### Training Configuration (`configs/train_config.py`)

```python
TRAIN_CONFIG = {
    'batch_size': 32,
    'num_epochs': 30,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'optimizer': 'adam',
    'scheduler': 'step',
    'step_size': 10,
    'gamma': 0.1,
    'num_workers': 4,
    'early_stopping_patience': 10,
}
```

## Quantization Backend Selection

- **fbgemm** (default): Optimized for Intel/AMD x86 CPUs
- **qnnpack**: Optimized for ARM CPUs (mobile devices, Raspberry Pi)

Change backend in `train_qat.py`:
```bash
# For ARM devices
python train_qat.py --backend qnnpack ...
```

## Usage Example Workflow

Complete workflow from training to deployment:

```bash
# 1. Train FP32 baseline model
python train.py --data_dir data --epochs 30 --batch_size 32

# 2. Apply Quantization-Aware Training
python train_qat.py --checkpoint checkpoints/best_model.pth --epochs 10

# 3. Evaluate both models
python evaluate.py --model checkpoints/best_model.pth --output_dir results/fp32
python evaluate.py --model checkpoints/quantized_model.pth --quantized --output_dir results/int8

# 4. Test inference
python inference.py --model checkpoints/quantized_model.pth --quantized --image test.jpg

# 5. Export for deployment
python export_model.py --model checkpoints/quantized_model.pth --quantized --format both --output models/final_model --validate
```

## Troubleshooting

### Issue: Module Fusion Errors
**Solution:** Ensure Conv-BN-ReLU patterns match. MobileNetV2 uses ReLU6.

### Issue: Quantization Observer Errors
**Solution:** Verify qconfig is set before `prepare_qat()` call.

### Issue: Large Accuracy Drop After Quantization
**Solution:**
- Use QAT instead of static quantization
- Increase QAT training epochs
- Lower learning rate for QAT

### Issue: Slow INT8 Inference
**Solution:**
- Use correct backend (fbgemm for x86)
- Run on CPU (quantization optimized for CPU)
- Verify model is actually quantized

### Issue: CUDA Out of Memory
**Solution:**
- Reduce batch size
- Use gradient accumulation
- Train on CPU (slower but works)

## Citations

If you use this code, please cite:

```bibtex
@article{sandler2018mobilenetv2,
  title={MobileNetV2: Inverted Residuals and Linear Bottlenecks},
  author={Sandler, Mark and Howard, Andrew and Zhu, Menglong and Zhmoginov, Andrey and Chen, Liang-Chieh},
  journal={CVPR},
  year={2018}
}
```

## License

This project is provided for educational and research purposes.

## Acknowledgments

- MobileNetV2 architecture from torchvision.models
- PyTorch quantization framework
- Pre-trained ImageNet weights
