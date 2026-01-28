"""Run inference on images using trained model."""

import argparse
import os
import torch
from PIL import Image
import numpy as np

from models import MobileNetV2Binary, QuantizableMobileNetV2Binary
from utils import get_val_transforms


def load_model(model_path, quantized=False, device='cpu'):
    """
    Load trained model.

    Args:
        model_path (str): Path to model checkpoint
        quantized (bool): Whether model is quantized
        device (str): Device to load model on

    Returns:
        torch.nn.Module: Loaded model
    """
    if quantized:
        # Load quantized model
        fp32_model = MobileNetV2Binary(pretrained=False, freeze_features=False)
        model = QuantizableMobileNetV2Binary(fp32_model)
        model.fuse_model()
        model.prepare_qat(backend='fbgemm')
        model.eval()
        torch.quantization.convert(model, inplace=True)
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        # Load FP32 model
        checkpoint = torch.load(model_path, map_location=device)
        model = MobileNetV2Binary(pretrained=False, freeze_features=False)
        model.load_state_dict(checkpoint['model_state_dict'])

    model = model.to(device)
    model.eval()

    return model


def preprocess_image(image_path):
    """
    Load and preprocess image.

    Args:
        image_path (str): Path to image

    Returns:
        torch.Tensor: Preprocessed image tensor
    """
    image = Image.open(image_path).convert('RGB')
    transform = get_val_transforms()
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return image_tensor


def predict_single(model, image_path, device, class_names=['no_human', 'human']):
    """
    Run inference on a single image.

    Args:
        model: Trained model
        image_path (str): Path to image
        device: Device to run inference on
        class_names (list): List of class names

    Returns:
        dict: Prediction results
    """
    # Preprocess image
    image_tensor = preprocess_image(image_path).to(device)

    # Run inference
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = probabilities.max(1)

    # Get results
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()

    results = {
        'image_path': image_path,
        'predicted_class': predicted_class,
        'confidence': confidence_score,
        'probabilities': {
            class_names[i]: probabilities[0][i].item()
            for i in range(len(class_names))
        }
    }

    return results


def predict_batch(model, image_dir, device, class_names=['no_human', 'human']):
    """
    Run inference on all images in a directory.

    Args:
        model: Trained model
        image_dir (str): Directory containing images
        device: Device to run inference on
        class_names (list): List of class names

    Returns:
        list: List of prediction results
    """
    # Get all image files
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if os.path.splitext(f)[1].lower() in valid_extensions
    ]

    if not image_files:
        print(f"No images found in {image_dir}")
        return []

    print(f"Found {len(image_files)} images")

    # Run inference on each image
    results = []
    for image_path in image_files:
        try:
            result = predict_single(model, image_path, device, class_names)
            results.append(result)
            print(f"{os.path.basename(image_path)}: {result['predicted_class']} ({result['confidence']:.2%})")
        except Exception as e:
            print(f"Error processing {image_path}: {e}")

    return results


def main(args):
    # Set device
    if args.quantized:
        device = torch.device('cpu')
        print("Using CPU for quantized model")
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, quantized=args.quantized, device=device)
    print("Model loaded successfully")

    # Class names
    class_names = args.class_names.split(',') if args.class_names else ['no_human', 'human']
    print(f"Class names: {class_names}")

    # Run inference
    if args.image:
        # Single image inference
        print(f"\nRunning inference on {args.image}...")
        result = predict_single(model, args.image, device, class_names)

        print("\n" + "="*50)
        print("PREDICTION RESULTS")
        print("="*50)
        print(f"Image: {result['image_path']}")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("\nProbabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.2%}")
        print("="*50)

        # Save results if output directory specified
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            import json
            result_path = os.path.join(args.output_dir, 'prediction.json')
            with open(result_path, 'w') as f:
                json.dump(result, f, indent=4)
            print(f"\nResults saved to {result_path}")

    elif args.batch:
        # Batch inference
        print(f"\nRunning batch inference on {args.batch}...")
        results = predict_batch(model, args.batch, device, class_names)

        # Print summary
        print("\n" + "="*50)
        print("BATCH PREDICTION SUMMARY")
        print("="*50)
        print(f"Total images: {len(results)}")

        # Count predictions
        class_counts = {class_name: 0 for class_name in class_names}
        for result in results:
            class_counts[result['predicted_class']] += 1

        print("\nPrediction counts:")
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count}")

        # Average confidence
        avg_confidence = np.mean([r['confidence'] for r in results])
        print(f"\nAverage confidence: {avg_confidence:.2%}")
        print("="*50)

        # Save results if output directory specified
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            import json
            result_path = os.path.join(args.output_dir, 'batch_predictions.json')
            with open(result_path, 'w') as f:
                json.dump(results, f, indent=4)
            print(f"\nResults saved to {result_path}")

    else:
        print("Error: Must specify either --image or --batch")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference with MobileNetV2 model')

    # Model
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--quantized', action='store_true',
                        help='Model is quantized (INT8)')

    # Input
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image', type=str,
                       help='Path to single image for inference')
    group.add_argument('--batch', type=str,
                       help='Directory containing images for batch inference')

    # Classes
    parser.add_argument('--class_names', type=str, default='no_human,human',
                        help='Comma-separated class names (default: no_human,human)')

    # Output
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save prediction results')

    args = parser.parse_args()
    main(args)
