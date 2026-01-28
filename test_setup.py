"""Test script to verify installation and basic functionality."""

import sys
import torch
import torchvision

print("="*60)
print("ENVIRONMENT VERIFICATION")
print("="*60)

# Check Python version
print(f"\nPython version: {sys.version}")

# Check PyTorch version
print(f"PyTorch version: {torch.__version__}")
print(f"TorchVision version: {torchvision.__version__}")

# Check CUDA availability
cuda_available = torch.cuda.is_available()
print(f"CUDA available: {cuda_available}")
if cuda_available:
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU device: {torch.cuda.get_device_name(0)}")

# Check quantization backend
print(f"\nQuantization backend: {torch.backends.quantized.engine}")

# Test model creation
print("\n" + "="*60)
print("MODEL VERIFICATION")
print("="*60)

try:
    from models import MobileNetV2Binary, QuantizableMobileNetV2Binary

    # Create FP32 model
    print("\nCreating FP32 model...")
    fp32_model = MobileNetV2Binary(pretrained=False)
    print(f"✓ FP32 model created successfully")
    print(f"  Trainable parameters: {fp32_model.get_num_trainable_params():,}")
    print(f"  Total parameters: {fp32_model.get_num_total_params():,}")

    # Test forward pass
    print("\nTesting FP32 forward pass...")
    x = torch.randn(2, 3, 224, 224)
    output = fp32_model(x)
    print(f"✓ Forward pass successful")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    assert output.shape == (2, 2), "Output shape should be (batch_size, 2)"
    print(f"  ✓ Output shape correct")

    # Test quantizable model
    print("\nCreating quantizable model...")
    qmodel = QuantizableMobileNetV2Binary(fp32_model)
    print(f"✓ Quantizable model created successfully")

    # Test fusion
    print("\nTesting module fusion...")
    qmodel.fuse_model()
    print(f"✓ Module fusion successful")

    # Test QAT preparation
    print("\nTesting QAT preparation...")
    qmodel.prepare_qat(backend='fbgemm')
    print(f"✓ QAT preparation successful")

    print("\n" + "="*60)
    print("ALL TESTS PASSED!")
    print("="*60)
    print("\nYour environment is ready for training.")
    print("\nNext steps:")
    print("1. Prepare your dataset in the 'data' folder")
    print("2. Run: python train.py --data_dir data")
    print("3. Run: python train_qat.py --checkpoint checkpoints/best_model.pth")
    print("="*60)

except Exception as e:
    print(f"\n✗ Error: {e}")
    print("\nPlease check:")
    print("1. All dependencies are installed: pip install -r requirements.txt")
    print("2. You're in the correct directory")
    print("3. All model files exist in the models/ folder")
    sys.exit(1)


# Test utilities
print("\n" + "="*60)
print("UTILITIES VERIFICATION")
print("="*60)

try:
    from utils import get_train_transforms, get_val_transforms
    print("\n✓ Transform utilities imported successfully")

    from utils import calculate_metrics, print_metrics
    print("✓ Metrics utilities imported successfully")

    # Test metrics calculation
    import numpy as np
    y_true = [0, 1, 1, 0, 1, 0, 1, 1]
    y_pred = [0, 1, 1, 0, 0, 0, 1, 1]
    y_probs = np.random.rand(8, 2)
    y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)

    metrics = calculate_metrics(y_true, y_pred, y_probs)
    print(f"✓ Metrics calculation successful")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")

    from configs import MODEL_CONFIG, TRAIN_CONFIG, QUANTIZATION_CONFIG
    print("✓ Configuration files imported successfully")

    print("\n" + "="*60)
    print("UTILITIES TESTS PASSED!")
    print("="*60)

except Exception as e:
    print(f"\n✗ Error in utilities: {e}")
    sys.exit(1)
