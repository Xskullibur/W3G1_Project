"""Train FP32 MobileNetV2 binary classifier."""

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from models import MobileNetV2Binary
from utils import create_dataloaders, get_class_weights
from configs import TRAIN_CONFIG, MODEL_CONFIG


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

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
def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc='Validation'):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    val_loss = running_loss / total
    val_acc = 100. * correct / total

    return val_loss, val_acc


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataloaders
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    if train_loader is None:
        print("Error: Training data not found!")
        return

    # Calculate class weights for imbalanced datasets
    class_weights = None
    if args.use_class_weights:
        class_weights = get_class_weights(train_loader.dataset)
        class_weights = class_weights.to(device)

    # Create model
    print("\nCreating model...")
    model = MobileNetV2Binary(
        pretrained=MODEL_CONFIG['pretrained'],
        freeze_features=True,  # Start with frozen backbone
        dropout=MODEL_CONFIG['dropout']
    )
    model = model.to(device)

    print(f"Trainable parameters: {model.get_num_trainable_params():,}")
    print(f"Total parameters: {model.get_num_total_params():,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = StepLR(
        optimizer,
        step_size=args.step_size,
        gamma=args.gamma
    )

    # Training history
    train_losses = []
    val_losses = []
    val_accuracies = []
    best_val_acc = 0.0
    patience_counter = 0

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"\nStarting training for {args.epochs} epochs...")
    print("="*70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-"*70)

        # Unfreeze backbone after specified epochs
        if epoch == MODEL_CONFIG['freeze_backbone_epochs']:
            print("\nUnfreezing backbone for fine-tuning...")
            model.unfreeze_backbone()
            # Lower learning rate for fine-tuning
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr / 10
            print(f"Learning rate reduced to: {args.lr / 10}")

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

        # Validate
        if val_loader is not None:
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)

            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0

                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'train_acc': train_acc,
                    'train_loss': train_loss,
                    'class_names': class_names
                }

                save_path = os.path.join(args.save_dir, 'best_model.pth')
                torch.save(checkpoint, save_path)
                print(f"Best model saved! Val Acc: {val_acc:.2f}%")
            else:
                patience_counter += 1

            # Early stopping
            if patience_counter >= args.patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break

        # Step scheduler
        scheduler.step()
        print(f"Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

    # Save final model
    final_checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_accuracies': val_accuracies,
        'class_names': class_names
    }
    final_path = os.path.join(args.save_dir, 'last_model.pth')
    torch.save(final_checkpoint, final_path)
    print(f"\nFinal model saved to {final_path}")

    print("\n" + "="*70)
    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print("="*70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MobileNetV2 binary classifier')

    # Data
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Directory containing train/val/test folders')

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=TRAIN_CONFIG['num_epochs'],
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=TRAIN_CONFIG['batch_size'],
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=TRAIN_CONFIG['learning_rate'],
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=TRAIN_CONFIG['weight_decay'],
                        help='Weight decay')
    parser.add_argument('--step_size', type=int, default=TRAIN_CONFIG['step_size'],
                        help='Scheduler step size')
    parser.add_argument('--gamma', type=float, default=TRAIN_CONFIG['gamma'],
                        help='Scheduler gamma')
    parser.add_argument('--num_workers', type=int, default=TRAIN_CONFIG['num_workers'],
                        help='Number of data loading workers')
    parser.add_argument('--patience', type=int, default=TRAIN_CONFIG['early_stopping_patience'],
                        help='Early stopping patience')

    # Other
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--use_class_weights', action='store_true',
                        help='Use class weights for imbalanced datasets')

    args = parser.parse_args()
    main(args)
