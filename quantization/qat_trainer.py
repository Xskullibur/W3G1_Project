"""Quantization-Aware Training (QAT) trainer."""

import os
import time
import torch
import torch.nn as nn
from tqdm import tqdm


class QATTrainer:
    """
    Trainer for Quantization-Aware Training.

    Args:
        model: Quantizable model prepared for QAT
        device: torch.device for training
        criterion: Loss function
        optimizer: Optimizer for training
        train_loader: Training data loader
        val_loader: Validation data loader (optional)
    """

    def __init__(self, model, device, criterion, optimizer, train_loader, val_loader=None):
        self.model = model
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

    def train_epoch(self):
        """Train for one epoch with fake quantization."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    @torch.no_grad()
    def validate(self):
        """Validate the model."""
        if self.val_loader is None:
            return None, None

        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(self.val_loader, desc='Validation'):
            images, labels = images.to(self.device), labels.to(self.device)

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        val_loss = running_loss / total
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def train(self, num_epochs, save_path=None):
        """
        Train the model for specified number of epochs.

        Args:
            num_epochs (int): Number of epochs to train
            save_path (str, optional): Path to save best model

        Returns:
            dict: Training history
        """
        best_val_acc = 0.0
        print(f"\nStarting QAT training for {num_epochs} epochs...")
        print(f"Device: {self.device}")

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)

            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)

            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

            # Validate
            if self.val_loader is not None:
                val_loss, val_acc = self.validate()
                self.val_losses.append(val_loss)
                self.val_accuracies.append(val_acc)

                print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

                # Save best model
                if save_path and val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_acc': val_acc,
                        'val_loss': val_loss,
                    }, save_path)
                    print(f"Best model saved with val_acc: {val_acc:.2f}%")

        print("\nQAT training completed!")

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'best_val_acc': best_val_acc
        }

    def convert_to_quantized(self):
        """Convert the model to fully quantized INT8."""
        print("\nConverting model to INT8 quantized...")
        self.model.eval()
        self.model.convert_to_quantized()
        print("Conversion complete!")

    def save_quantized_model(self, save_path):
        """
        Save the quantized model.

        Args:
            save_path (str): Path to save the model
        """
        torch.save(self.model.state_dict(), save_path)
        print(f"Quantized model saved to {save_path}")

    def benchmark_model(self, num_iterations=100):
        """
        Benchmark inference speed.

        Args:
            num_iterations (int): Number of iterations for benchmarking

        Returns:
            float: Average inference time in milliseconds
        """
        self.model.eval()
        dummy_input = torch.randn(1, 3, 224, 224).to(self.device)

        # Warm-up
        for _ in range(10):
            _ = self.model(dummy_input)

        # Benchmark
        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = self.model(dummy_input)

        total_time = time.time() - start_time
        avg_time_ms = (total_time / num_iterations) * 1000

        print(f"\nBenchmark Results:")
        print(f"Average inference time: {avg_time_ms:.2f} ms")

        return avg_time_ms

    def get_model_size(self):
        """
        Calculate model size in MB.

        Returns:
            float: Model size in MB
        """
        import tempfile

        # Save model to temporary file
        with tempfile.NamedTemporaryFile(delete=True) as tmp:
            torch.save(self.model.state_dict(), tmp.name)
            size_mb = os.path.getsize(tmp.name) / (1024 * 1024)

        print(f"Model size: {size_mb:.2f} MB")
        return size_mb
