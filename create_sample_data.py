"""
Create sample synthetic data for testing the pipeline.
This generates random images to test the training workflow.
"""

import os
import numpy as np
from PIL import Image
import argparse


def create_random_image(size=(224, 224), color_mode='RGB'):
    """
    Create a random image.

    Args:
        size (tuple): Image size (height, width)
        color_mode (str): Color mode ('RGB' or 'L')

    Returns:
        PIL.Image: Random image
    """
    if color_mode == 'RGB':
        img_array = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
    else:
        img_array = np.random.randint(0, 256, size, dtype=np.uint8)

    return Image.fromarray(img_array, mode=color_mode)


def create_sample_dataset(output_dir, num_samples_per_class=50, splits=None):
    """
    Create a sample dataset with random images.

    Args:
        output_dir (str): Output directory for dataset
        num_samples_per_class (int): Number of samples per class
        splits (dict): Dictionary with split names and sample counts
                       e.g., {'train': 100, 'val': 20, 'test': 20}
    """
    if splits is None:
        splits = {
            'train': num_samples_per_class,
            'val': max(num_samples_per_class // 5, 10),
            'test': max(num_samples_per_class // 5, 10)
        }

    classes = ['human', 'no_human']

    print("Creating sample dataset...")
    print(f"Output directory: {output_dir}")
    print(f"Splits: {splits}")
    print(f"Classes: {classes}")

    total_images = 0

    for split, count in splits.items():
        print(f"\nCreating {split} split...")

        for class_name in classes:
            # Create directory
            class_dir = os.path.join(output_dir, split, class_name)
            os.makedirs(class_dir, exist_ok=True)

            # Generate images
            for i in range(count):
                # Create random image
                img = create_random_image()

                # Save image
                img_path = os.path.join(class_dir, f'image_{i:04d}.jpg')
                img.save(img_path, quality=95)

                total_images += 1

            print(f"  {class_name}: {count} images created")

    print(f"\nTotal images created: {total_images}")
    print("\nDataset structure:")
    print(f"{output_dir}/")
    for split in splits.keys():
        print(f"├── {split}/")
        for class_name in classes:
            count = splits[split]
            print(f"│   ├── {class_name}/ ({count} images)")

    print("\nSample dataset created successfully!")
    print("\nNOTE: This is synthetic random data for testing purposes only.")
    print("Replace with real images for actual training.")


def main():
    parser = argparse.ArgumentParser(description='Create sample dataset for testing')

    parser.add_argument('--output_dir', type=str, default='data',
                        help='Output directory for dataset')
    parser.add_argument('--train_samples', type=int, default=100,
                        help='Number of training samples per class')
    parser.add_argument('--val_samples', type=int, default=20,
                        help='Number of validation samples per class')
    parser.add_argument('--test_samples', type=int, default=20,
                        help='Number of test samples per class')

    args = parser.parse_args()

    splits = {
        'train': args.train_samples,
        'val': args.val_samples,
        'test': args.test_samples
    }

    create_sample_dataset(args.output_dir, splits=splits)

    # Print next steps
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("\n1. Verify the dataset:")
    print(f"   ls -la {args.output_dir}/train/human/")
    print("\n2. Test the training pipeline:")
    print("   python train.py --epochs 2 --batch_size 16")
    print("\n3. Replace with real data when ready")
    print("="*60)


if __name__ == '__main__':
    main()
