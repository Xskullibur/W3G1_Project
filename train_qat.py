"""Train quantized model using Quantization-Aware Training (QAT)."""

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim

from models import MobileNetV2Binary, QuantizableMobileNetV2Binary
from utils import create_dataloaders
from quantization import QATTrainer
from configs import QUANTIZATION_CONFIG


def main(args):
    # Set device (QAT training can use GPU, but final model runs on CPU)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Using device: {device}")

    # Load datasets
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    if train_loader is None:
        print("Error: Training data not found!")
        return

    # Load pre-trained FP32 model
    print(f"\nLoading FP32 model from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    fp32_model = MobileNetV2Binary(
        pretrained=False,  # We'll load from checkpoint
        freeze_features=False,
        dropout=0.2
    )
    fp32_model.load_state_dict(checkpoint['model_state_dict'])
    fp32_model = fp32_model.to(device)

    print("FP32 model loaded successfully")

    # Evaluate FP32 baseline
    print("\nEvaluating FP32 baseline...")
    fp32_model.eval()
    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = fp32_model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    fp32_acc = 100. * correct / total
    print(f"FP32 Baseline Accuracy: {fp32_acc:.2f}%")

    # Wrap model for quantization
    print("\nPreparing model for QAT...")
    qmodel = QuantizableMobileNetV2Binary(fp32_model)
    qmodel = qmodel.to(device)

    # Fuse modules
    print("Fusing modules...")
    qmodel.fuse_model()

    # Prepare for QAT
    print(f"Preparing QAT with backend: {args.backend}...")
    qmodel.prepare_qat(backend=args.backend)

    # QAT optimizer (use very low learning rate)
    optimizer = optim.Adam(
        qmodel.parameters(),
        lr=args.lr
    )

    # Create QAT trainer
    trainer = QATTrainer(
        model=qmodel,
        device=device,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader
    )

    # Train with QAT
    print("\n" + "="*70)
    print("Starting Quantization-Aware Training")
    print("="*70)

    history = trainer.train(
        num_epochs=args.epochs,
        save_path=os.path.join(args.save_dir, 'best_qat_model.pth')
    )

    # Convert to quantized model
    trainer.convert_to_quantized()

    # Move to CPU for quantized inference
    print("\nMoving quantized model to CPU for evaluation...")
    qmodel = qmodel.cpu()
    device = torch.device('cpu')

    # Evaluate quantized model
    print("\nEvaluating INT8 quantized model...")
    qmodel.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = qmodel(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    int8_acc = 100. * correct / total
    print(f"INT8 Quantized Accuracy: {int8_acc:.2f}%")

    # Compare performance
    print("\n" + "="*70)
    print("QUANTIZATION RESULTS")
    print("="*70)
    print(f"FP32 Accuracy:  {fp32_acc:.2f}%")
    print(f"INT8 Accuracy:  {int8_acc:.2f}%")
    print(f"Accuracy Drop:  {fp32_acc - int8_acc:.2f}%")

    # Benchmark speed
    print("\nBenchmarking inference speed...")
    avg_time = trainer.benchmark_model(num_iterations=100)

    # Get model size
    model_size = trainer.get_model_size()

    # Save quantized model
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, args.output_name)
    trainer.save_quantized_model(save_path)

    # Save metadata
    metadata = {
        'fp32_accuracy': fp32_acc,
        'int8_accuracy': int8_acc,
        'accuracy_drop': fp32_acc - int8_acc,
        'model_size_mb': model_size,
        'avg_inference_time_ms': avg_time,
        'backend': args.backend,
        'qat_epochs': args.epochs,
        'qat_lr': args.lr,
        'class_names': class_names
    }

    import json
    metadata_path = os.path.join(args.save_dir, 'quantization_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata saved to {metadata_path}")

    print("\n" + "="*70)
    print("QAT training and quantization completed successfully!")
    print("="*70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Quantization-Aware Training for MobileNetV2')

    # Model
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to pre-trained FP32 model checkpoint')

    # Data
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing train/val/test folders')

    # QAT hyperparameters
    parser.add_argument('--epochs', type=int, default=QUANTIZATION_CONFIG['qat_epochs'],
                        help='Number of QAT epochs')
    parser.add_argument('--lr', type=float, default=QUANTIZATION_CONFIG['qat_learning_rate'],
                        help='QAT learning rate')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    # Quantization settings
    parser.add_argument('--backend', type=str, default=QUANTIZATION_CONFIG['backend'],
                        choices=['fbgemm', 'qnnpack'],
                        help='Quantization backend (fbgemm for x86, qnnpack for ARM)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU usage even if GPU is available')

    # Output
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save quantized model')
    parser.add_argument('--output_name', type=str, default='quantized_model.pth',
                        help='Output filename for quantized model')

    args = parser.parse_args()
    main(args)
