# Quick Start Guide

Get started with MobileNetV2 Human Detection in 5 minutes.

## 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python test_setup.py
```

## 2. Prepare Dataset

Create the following directory structure:

```bash
mkdir -p data/train/human data/train/no_human
mkdir -p data/val/human data/val/no_human
mkdir -p data/test/human data/test/no_human
```

Place your images in the appropriate folders:
- `data/train/human/` - Training images with humans
- `data/train/no_human/` - Training images without humans
- Similar for `val/` and `test/`

## 3. Train FP32 Model

```bash
python train.py --data_dir data --epochs 30 --batch_size 32
```

This will:
- Train for 30 epochs
- Save best model to `checkpoints/best_model.pth`
- Use transfer learning (5 epochs frozen + 25 epochs fine-tuning)

## 4. Apply Quantization-Aware Training

```bash
python train_qat.py --checkpoint checkpoints/best_model.pth --epochs 10
```

This will:
- Load the FP32 model
- Apply QAT for 10 epochs
- Save quantized model to `checkpoints/quantized_model.pth`
- Compare FP32 vs INT8 performance

## 5. Evaluate Model

```bash
# Evaluate FP32 model
python evaluate.py --model checkpoints/best_model.pth --output_dir results/fp32

# Evaluate INT8 quantized model
python evaluate.py --model checkpoints/quantized_model.pth --quantized --output_dir results/int8
```

## 6. Run Inference

```bash
# Single image
python inference.py --model checkpoints/quantized_model.pth --quantized --image test.jpg

# Batch of images
python inference.py --model checkpoints/quantized_model.pth --quantized --batch images_folder/
```

## 7. Export for Deployment

```bash
# Export to TorchScript
python export_model.py \
    --model checkpoints/quantized_model.pth \
    --quantized \
    --format torchscript \
    --output models/deployed_model.pt \
    --validate
```

## Common Use Cases

### Quick Test with Minimal Data

```bash
# Train with small dataset for testing
python train.py --data_dir data --epochs 5 --batch_size 16

# Quick QAT
python train_qat.py --checkpoint checkpoints/best_model.pth --epochs 3
```

### Production Training

```bash
# Full training with all optimizations
python train.py \
    --data_dir data \
    --epochs 30 \
    --batch_size 32 \
    --use_class_weights

# Full QAT
python train_qat.py \
    --checkpoint checkpoints/best_model.pth \
    --epochs 10 \
    --lr 0.00001
```

### ARM Device Deployment (Raspberry Pi, Mobile)

```bash
# Train with qnnpack backend
python train_qat.py \
    --checkpoint checkpoints/best_model.pth \
    --backend qnnpack \
    --cpu

# Export for deployment
python export_model.py \
    --model checkpoints/quantized_model.pth \
    --quantized \
    --format onnx \
    --output models/mobile_model.onnx
```

## Expected Timeline

- **Data preparation:** 30 minutes
- **FP32 training:** 2-4 hours (GPU) or 8-12 hours (CPU)
- **QAT training:** 30-60 minutes (GPU) or 2-4 hours (CPU)
- **Evaluation:** 5-10 minutes
- **Total:** ~4-6 hours

## Minimal Hardware Requirements

### Training
- **CPU:** Modern multi-core processor
- **RAM:** 8GB minimum, 16GB recommended
- **GPU:** Optional but highly recommended (NVIDIA with CUDA support)
- **Storage:** 10GB free space

### Inference (Deployed Model)
- **CPU:** Any modern CPU (x86 or ARM)
- **RAM:** 2GB
- **Storage:** 100MB

## Troubleshooting

### Out of Memory
```bash
# Reduce batch size
python train.py --batch_size 16
```

### No GPU Available
```bash
# Training will automatically use CPU
# Just slower, but works fine
python train.py --data_dir data
```

### ImportError
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
```

## Next Steps

After completing the quick start:
1. Read the full [README.md](README.md) for detailed options
2. Experiment with different hyperparameters
3. Try your own dataset
4. Deploy to your target device

## Support

If you encounter issues:
1. Run `python test_setup.py` to verify installation
2. Check that PyTorch version is 1.10.0
3. Ensure dataset is properly organized
4. Review error messages carefully
