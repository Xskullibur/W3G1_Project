"""Evaluate trained model on test dataset."""

import argparse
import os
import time
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from models import MobileNetV2Binary, QuantizableMobileNetV2Binary
from utils import create_dataloaders, calculate_metrics, plot_confusion_matrix, plot_roc_curve, save_metrics_report, print_metrics


def evaluate_model(model, dataloader, device, criterion):
    """
    Evaluate model on dataset.

    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        criterion: Loss function

    Returns:
        tuple: (loss, accuracy, all_labels, all_predictions, all_probabilities)
    """
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Evaluating'):
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Get predictions and probabilities
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            # Store results
            running_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    # Calculate metrics
    total_loss = running_loss / len(dataloader.dataset)
    accuracy = 100. * sum(np.array(all_labels) == np.array(all_predictions)) / len(all_labels)

    return total_loss, accuracy, all_labels, all_predictions, all_probabilities


def benchmark_inference(model, device, num_iterations=100):
    """
    Benchmark inference speed.

    Args:
        model: Model to benchmark
        device: Device to run benchmark on
        num_iterations: Number of iterations

    Returns:
        float: Average inference time in milliseconds
    """
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224).to(device)

    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(dummy_input)

    total_time = time.time() - start_time
    avg_time_ms = (total_time / num_iterations) * 1000

    return avg_time_ms


def get_model_size(model_path):
    """
    Get model file size in MB.

    Args:
        model_path: Path to model file

    Returns:
        float: Model size in MB
    """
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    return size_mb


def main(args):
    # Set device
    if args.quantized:
        # Quantized models run on CPU
        device = torch.device('cpu')
        print("Using CPU for quantized model evaluation")
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

    # Load dataset
    print("\nLoading dataset...")
    _, _, test_loader, class_names = create_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    if test_loader is None:
        print("Error: Test data not found!")
        return

    print(f"Test dataset: {len(test_loader.dataset)} images")
    print(f"Class names: {class_names}")

    # Load model
    print(f"\nLoading model from {args.model}...")

    if args.quantized:
        # Load quantized model
        fp32_model = MobileNetV2Binary(pretrained=False, freeze_features=False)
        model = QuantizableMobileNetV2Binary(fp32_model)
        model.fuse_model()
        model.prepare_qat(backend='fbgemm')
        model.eval()
        torch.quantization.convert(model, inplace=True)
        model.load_state_dict(torch.load(args.model, map_location=device))
        print("Quantized model loaded")
    else:
        # Load FP32 model
        checkpoint = torch.load(args.model, map_location=device)
        model = MobileNetV2Binary(pretrained=False, freeze_features=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("FP32 model loaded")

    model = model.to(device)

    # Evaluate
    print("\nEvaluating model...")
    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc, all_labels, all_predictions, all_probabilities = evaluate_model(
        model, test_loader, device, criterion
    )

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")

    # Calculate detailed metrics
    print("\nCalculating detailed metrics...")
    all_probabilities = np.array(all_probabilities)
    metrics = calculate_metrics(all_labels, all_predictions, all_probabilities)

    # Print metrics
    print_metrics(metrics)

    # Benchmark inference speed
    print("\nBenchmarking inference speed...")
    avg_time_ms = benchmark_inference(model, device, num_iterations=args.benchmark_iterations)
    print(f"Average inference time: {avg_time_ms:.2f} ms per image")
    print(f"Throughput: {1000/avg_time_ms:.2f} images/second")

    # Get model size
    model_size_mb = get_model_size(args.model)
    print(f"\nModel size: {model_size_mb:.2f} MB")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Plot confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(cm, class_names, save_path=cm_path)

    cm_norm_path = os.path.join(args.output_dir, 'confusion_matrix_normalized.png')
    plot_confusion_matrix(cm, class_names, save_path=cm_norm_path, normalize=True)

    # Plot ROC curve
    if 'roc_auc' in metrics:
        roc_path = os.path.join(args.output_dir, 'roc_curve.png')
        plot_roc_curve(all_labels, all_probabilities[:, 1], save_path=roc_path)

    # Save metrics report
    metrics['test_loss'] = test_loss
    metrics['test_accuracy'] = test_acc
    metrics['avg_inference_time_ms'] = avg_time_ms
    metrics['throughput_images_per_sec'] = 1000 / avg_time_ms
    metrics['model_size_mb'] = model_size_mb
    metrics['model_type'] = 'INT8_quantized' if args.quantized else 'FP32'
    metrics['class_names'] = class_names

    report_path = os.path.join(args.output_dir, 'evaluation_report.json')
    save_metrics_report(metrics, report_path)

    print(f"\nEvaluation complete! Results saved to {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate MobileNetV2 model')

    # Model
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--quantized', action='store_true',
                        help='Model is quantized (INT8)')

    # Data
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing test data')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    # Benchmarking
    parser.add_argument('--benchmark_iterations', type=int, default=100,
                        help='Number of iterations for speed benchmark')

    # Output
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save evaluation results')

    args = parser.parse_args()
    main(args)
