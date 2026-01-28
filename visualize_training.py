"""Visualize training history and results."""

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import os


def plot_training_history(checkpoint_path, output_dir='results'):
    """
    Plot training history from checkpoint.

    Args:
        checkpoint_path (str): Path to checkpoint file
        output_dir (str): Directory to save plots
    """
    import torch

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Extract history
    train_losses = checkpoint.get('train_losses', [])
    val_losses = checkpoint.get('val_losses', [])
    val_accuracies = checkpoint.get('val_accuracies', [])

    if not train_losses:
        print("No training history found in checkpoint")
        return

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Plot losses
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss plot
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    if val_losses:
        ax1.plot(epochs[:len(val_losses)], val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    if val_accuracies:
        ax2.plot(epochs[:len(val_accuracies)], val_accuracies, 'g-', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Mark best accuracy
        best_acc_epoch = np.argmax(val_accuracies) + 1
        best_acc = max(val_accuracies)
        ax2.plot(best_acc_epoch, best_acc, 'ro', markersize=10, label=f'Best: {best_acc:.2f}%')
        ax2.legend(fontsize=10)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'training_history.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()

    # Print summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Total epochs: {len(train_losses)}")
    print(f"Final training loss: {train_losses[-1]:.4f}")
    if val_losses:
        print(f"Final validation loss: {val_losses[-1]:.4f}")
    if val_accuracies:
        print(f"Best validation accuracy: {max(val_accuracies):.2f}% (epoch {best_acc_epoch})")
        print(f"Final validation accuracy: {val_accuracies[-1]:.2f}%")
    print("="*60)


def compare_models(fp32_report, int8_report, output_dir='results'):
    """
    Compare FP32 and INT8 models.

    Args:
        fp32_report (str): Path to FP32 evaluation report
        int8_report (str): Path to INT8 evaluation report
        output_dir (str): Directory to save plots
    """
    # Load reports
    with open(fp32_report, 'r') as f:
        fp32_metrics = json.load(f)

    with open(int8_report, 'r') as f:
        int8_metrics = json.load(f)

    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Accuracy comparison
    ax = axes[0, 0]
    models = ['FP32', 'INT8']
    accuracies = [fp32_metrics['accuracy'] * 100, int8_metrics['accuracy'] * 100]
    bars = ax.bar(models, accuracies, color=['#3498db', '#e74c3c'])
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # F1-Score comparison
    ax = axes[0, 1]
    f1_scores = [fp32_metrics['f1_macro'] * 100, int8_metrics['f1_macro'] * 100]
    bars = ax.bar(models, f1_scores, color=['#3498db', '#e74c3c'])
    ax.set_ylabel('F1-Score (%)', fontsize=12)
    ax.set_title('F1-Score Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(True, alpha=0.3, axis='y')

    for bar, f1 in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{f1:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Inference speed comparison
    ax = axes[1, 0]
    speeds = [fp32_metrics.get('avg_inference_time_ms', 0), int8_metrics.get('avg_inference_time_ms', 0)]
    bars = ax.bar(models, speeds, color=['#3498db', '#e74c3c'])
    ax.set_ylabel('Inference Time (ms)', fontsize=12)
    ax.set_title('Inference Speed Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    for bar, speed in zip(bars, speeds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{speed:.2f} ms', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Model size comparison
    ax = axes[1, 1]
    sizes = [fp32_metrics.get('model_size_mb', 0), int8_metrics.get('model_size_mb', 0)]
    bars = ax.bar(models, sizes, color=['#3498db', '#e74c3c'])
    ax.set_ylabel('Model Size (MB)', fontsize=12)
    ax.set_title('Model Size Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    for bar, size in zip(bars, sizes):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{size:.2f} MB', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nModel comparison plot saved to {save_path}")
    plt.close()

    # Print comparison summary
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    print(f"\nAccuracy:")
    print(f"  FP32: {accuracies[0]:.2f}%")
    print(f"  INT8: {accuracies[1]:.2f}%")
    print(f"  Drop: {accuracies[0] - accuracies[1]:.2f}%")

    if speeds[0] > 0 and speeds[1] > 0:
        print(f"\nInference Speed:")
        print(f"  FP32: {speeds[0]:.2f} ms")
        print(f"  INT8: {speeds[1]:.2f} ms")
        print(f"  Speedup: {speeds[0] / speeds[1]:.2f}x")

    if sizes[0] > 0 and sizes[1] > 0:
        print(f"\nModel Size:")
        print(f"  FP32: {sizes[0]:.2f} MB")
        print(f"  INT8: {sizes[1]:.2f} MB")
        print(f"  Reduction: {sizes[0] / sizes[1]:.2f}x")

    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Visualize training results')

    parser.add_argument('--checkpoint', type=str,
                        help='Path to checkpoint file for training history')
    parser.add_argument('--fp32_report', type=str,
                        help='Path to FP32 evaluation report (JSON)')
    parser.add_argument('--int8_report', type=str,
                        help='Path to INT8 evaluation report (JSON)')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save visualizations')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Plot training history
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            print("Plotting training history...")
            plot_training_history(args.checkpoint, args.output_dir)
        else:
            print(f"Checkpoint not found: {args.checkpoint}")

    # Compare models
    if args.fp32_report and args.int8_report:
        if os.path.exists(args.fp32_report) and os.path.exists(args.int8_report):
            print("\nComparing FP32 and INT8 models...")
            compare_models(args.fp32_report, args.int8_report, args.output_dir)
        else:
            print("One or both evaluation reports not found")

    if not args.checkpoint and not (args.fp32_report and args.int8_report):
        print("Please provide either --checkpoint or both --fp32_report and --int8_report")
        print("\nExamples:")
        print("  python visualize_training.py --checkpoint checkpoints/last_model.pth")
        print("  python visualize_training.py --fp32_report results/fp32/evaluation_report.json --int8_report results/int8/evaluation_report.json")


if __name__ == '__main__':
    main()
