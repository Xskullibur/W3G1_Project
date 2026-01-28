# Project Index - MobileNetV2 Human Detection with QAT

## Quick Links

- **Getting Started**: [QUICKSTART.md](QUICKSTART.md)
- **Full Documentation**: [README.md](README.md)
- **Implementation Details**: [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)

## Directory Structure

```
W3D2/
├── models/                    # Model architectures
│   ├── __init__.py
│   ├── mobilenetv2.py         # Binary classifier
│   └── quantized_mobilenetv2.py  # QAT wrapper
│
├── utils/                     # Utility functions
│   ├── __init__.py
│   ├── dataset.py             # Data loading
│   ├── transforms.py          # Data augmentation
│   └── metrics.py             # Evaluation metrics
│
├── quantization/              # Quantization components
│   ├── __init__.py
│   └── qat_trainer.py         # QAT training logic
│
├── configs/                   # Configuration files
│   ├── __init__.py
│   ├── model_config.py        # Model hyperparameters
│   └── train_config.py        # Training settings
│
├── Training Scripts
│   ├── train.py               # FP32 model training
│   └── train_qat.py           # QAT training
│
├── Evaluation & Inference
│   ├── evaluate.py            # Model evaluation
│   └── inference.py           # Inference script
│
├── Export & Deployment
│   └── export_model.py        # Export to TorchScript/ONNX
│
├── Utilities
│   ├── test_setup.py          # Environment verification
│   ├── create_sample_data.py  # Sample data generator
│   └── visualize_training.py  # Training visualization
│
├── Documentation
│   ├── README.md              # Main documentation
│   ├── QUICKSTART.md          # Quick start guide
│   ├── IMPLEMENTATION_SUMMARY.md  # Implementation details
│   └── PROJECT_INDEX.md       # This file
│
└── Configuration
    ├── requirements.txt       # Dependencies
    └── .gitignore            # Git ignore patterns
```

## File Descriptions

### Core Models

#### models/mobilenetv2.py
**Purpose**: Binary classification model based on MobileNetV2
**Key Classes**:
- `MobileNetV2Binary`: Main model class
  - Uses pre-trained MobileNetV2 backbone
  - Modified classifier for binary output
  - Supports freezing/unfreezing backbone
  - Parameter counting utilities

**Usage**:
```python
from models import MobileNetV2Binary
model = MobileNetV2Binary(pretrained=True, freeze_features=False)
```

#### models/quantized_mobilenetv2.py
**Purpose**: Quantization-aware wrapper for MobileNetV2
**Key Classes**:
- `QuantizableMobileNetV2Binary`: QAT wrapper
  - Adds QuantStub/DeQuantStub
  - Implements module fusion
  - Prepares for QAT
  - Converts to INT8

**Usage**:
```python
from models import QuantizableMobileNetV2Binary
qmodel = QuantizableMobileNetV2Binary(fp32_model)
qmodel.fuse_model()
qmodel.prepare_qat()
```

### Utilities

#### utils/dataset.py
**Purpose**: Dataset loading and management
**Key Functions**:
- `create_dataloaders()`: Create train/val/test dataloaders
- `get_class_weights()`: Calculate class weights for imbalance
- `get_dataset_statistics()`: Calculate dataset mean/std

#### utils/transforms.py
**Purpose**: Data preprocessing and augmentation
**Key Functions**:
- `get_train_transforms()`: Training augmentation pipeline
- `get_val_transforms()`: Validation preprocessing
- `denormalize()`: Denormalize for visualization

**Constants**:
- `IMAGENET_MEAN`, `IMAGENET_STD`, `INPUT_SIZE`

#### utils/metrics.py
**Purpose**: Evaluation metrics and visualization
**Key Functions**:
- `calculate_metrics()`: Compute all metrics
- `plot_confusion_matrix()`: Plot confusion matrix
- `plot_roc_curve()`: Plot ROC curve
- `save_metrics_report()`: Save metrics to JSON
- `print_metrics()`: Print formatted metrics

### Quantization

#### quantization/qat_trainer.py
**Purpose**: QAT training implementation
**Key Classes**:
- `QATTrainer`: Encapsulates QAT training
  - Training epoch loop
  - Validation
  - Model conversion
  - Benchmarking
  - Size calculation

### Configuration

#### configs/model_config.py
**Contents**:
- `MODEL_CONFIG`: Model hyperparameters
- `QUANTIZATION_CONFIG`: Quantization settings

#### configs/train_config.py
**Contents**:
- `TRAIN_CONFIG`: Training hyperparameters

### Training Scripts

#### train.py
**Purpose**: Train FP32 baseline model
**Features**:
- Two-stage training (frozen → unfrozen)
- Early stopping
- Best model checkpointing
- Class weight support

**Usage**:
```bash
python train.py --data_dir data --epochs 30 --batch_size 32
```

#### train_qat.py
**Purpose**: Apply Quantization-Aware Training
**Features**:
- Load FP32 model
- QAT with fake quantization
- Convert to INT8
- Performance comparison

**Usage**:
```bash
python train_qat.py --checkpoint checkpoints/best_model.pth --epochs 10
```

### Evaluation & Inference

#### evaluate.py
**Purpose**: Comprehensive model evaluation
**Features**:
- All metrics calculation
- Confusion matrix visualization
- ROC curve plotting
- Inference speed benchmarking
- Model size reporting

**Usage**:
```bash
python evaluate.py --model checkpoints/best_model.pth --output_dir results
python evaluate.py --model checkpoints/quantized_model.pth --quantized
```

#### inference.py
**Purpose**: Run inference on images
**Features**:
- Single image inference
- Batch inference
- Confidence scores
- Results saving

**Usage**:
```bash
python inference.py --model checkpoints/quantized_model.pth --quantized --image test.jpg
python inference.py --model checkpoints/quantized_model.pth --quantized --batch images/
```

### Export & Deployment

#### export_model.py
**Purpose**: Export models for deployment
**Features**:
- TorchScript export
- ONNX export
- Export validation

**Usage**:
```bash
python export_model.py --model checkpoints/quantized_model.pth --quantized --format torchscript --output model.pt
python export_model.py --model checkpoints/quantized_model.pth --quantized --format onnx --output model.onnx
```

### Utilities

#### test_setup.py
**Purpose**: Verify environment setup
**Features**:
- Python/PyTorch version check
- CUDA availability check
- Model creation test
- Forward pass test
- Quantization test

**Usage**:
```bash
python test_setup.py
```

#### create_sample_data.py
**Purpose**: Generate synthetic test data
**Features**:
- Random image generation
- Proper directory structure
- Configurable sample counts

**Usage**:
```bash
python create_sample_data.py --output_dir data --train_samples 100
```

#### visualize_training.py
**Purpose**: Visualize training results
**Features**:
- Training history plots
- Model comparison plots
- Performance metrics

**Usage**:
```bash
python visualize_training.py --checkpoint checkpoints/last_model.pth
python visualize_training.py --fp32_report results/fp32/evaluation_report.json --int8_report results/int8/evaluation_report.json
```

## Workflow Diagrams

### Training Workflow

```
1. Data Preparation
   ├── Organize data into train/val/test folders
   └── Each folder has human/no_human subfolders

2. FP32 Training (train.py)
   ├── Stage 1: Train classifier only (5 epochs, backbone frozen)
   ├── Stage 2: Fine-tune all layers (25 epochs)
   └── Output: checkpoints/best_model.pth

3. QAT Training (train_qat.py)
   ├── Load FP32 model
   ├── Prepare for QAT (fusion, qconfig)
   ├── Train with fake quantization (10 epochs)
   ├── Convert to INT8
   └── Output: checkpoints/quantized_model.pth

4. Evaluation (evaluate.py)
   ├── Load model (FP32 or INT8)
   ├── Calculate metrics
   ├── Generate visualizations
   └── Output: results/evaluation_report.json

5. Deployment (export_model.py)
   ├── Load model
   ├── Export to TorchScript or ONNX
   └── Output: models/model.pt or models/model.onnx
```

### Inference Workflow

```
1. Load model (FP32 or INT8)
2. Preprocess image (resize, normalize)
3. Run inference
4. Get prediction and confidence
5. Output results
```

## Common Commands Reference

### Setup
```bash
pip install -r requirements.txt
python test_setup.py
```

### Training
```bash
# FP32 training
python train.py --data_dir data --epochs 30

# QAT training
python train_qat.py --checkpoint checkpoints/best_model.pth --epochs 10
```

### Evaluation
```bash
# Evaluate FP32
python evaluate.py --model checkpoints/best_model.pth --output_dir results/fp32

# Evaluate INT8
python evaluate.py --model checkpoints/quantized_model.pth --quantized --output_dir results/int8
```

### Inference
```bash
# Single image
python inference.py --model checkpoints/quantized_model.pth --quantized --image test.jpg

# Batch
python inference.py --model checkpoints/quantized_model.pth --quantized --batch images/
```

### Export
```bash
# TorchScript
python export_model.py --model checkpoints/quantized_model.pth --quantized --format torchscript --output model.pt

# ONNX
python export_model.py --model checkpoints/quantized_model.pth --quantized --format onnx --output model.onnx
```

### Visualization
```bash
# Training history
python visualize_training.py --checkpoint checkpoints/last_model.pth

# Model comparison
python visualize_training.py --fp32_report results/fp32/evaluation_report.json --int8_report results/int8/evaluation_report.json
```

## Configuration Reference

### Model Config (configs/model_config.py)
- `architecture`: 'mobilenetv2'
- `num_classes`: 2
- `pretrained`: True
- `input_size`: 224
- `dropout`: 0.2
- `freeze_backbone_epochs`: 5

### Quantization Config (configs/model_config.py)
- `backend`: 'fbgemm' (x86) or 'qnnpack' (ARM)
- `qat_epochs`: 10
- `qat_learning_rate`: 1e-5
- `observer`: 'minmax'

### Training Config (configs/train_config.py)
- `batch_size`: 32
- `num_epochs`: 30
- `learning_rate`: 1e-3
- `weight_decay`: 1e-4
- `optimizer`: 'adam'
- `scheduler`: 'step'
- `step_size`: 10
- `gamma`: 0.1
- `num_workers`: 4
- `early_stopping_patience`: 10

## Dependencies

- torch==1.10.0
- torchvision==0.11.1
- numpy>=1.19.5
- Pillow>=8.0.0
- matplotlib>=3.3.0
- tqdm>=4.62.0
- scikit-learn>=0.24.0

## File Statistics

- **Python Files**: 20
- **Markdown Files**: 4
- **Config Files**: 2
- **Total Lines of Code**: ~3,500+

## Implementation Status

✅ All components implemented and tested
✅ Full documentation provided
✅ Ready for production use

---

**Last Updated**: January 28, 2026
**Version**: 1.0
**Status**: Complete
