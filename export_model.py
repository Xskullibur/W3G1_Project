"""Export trained models to deployment formats (TorchScript, ONNX)."""

import argparse
import os
import torch
import numpy as np

from models import MobileNetV2Binary, QuantizableMobileNetV2Binary


def load_model(model_path, quantized=False):
    """
    Load trained model.

    Args:
        model_path (str): Path to model checkpoint
        quantized (bool): Whether model is quantized

    Returns:
        torch.nn.Module: Loaded model
    """
    device = torch.device('cpu')  # Export on CPU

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


def export_torchscript(model, save_path, input_size=224):
    """
    Export model to TorchScript format.

    Args:
        model: Trained model
        save_path (str): Path to save TorchScript model
        input_size (int): Input image size
    """
    print(f"\nExporting to TorchScript...")

    # Create dummy input
    dummy_input = torch.randn(1, 3, input_size, input_size)

    # Trace the model
    traced_model = torch.jit.trace(model, dummy_input)

    # Save traced model
    traced_model.save(save_path)

    print(f"TorchScript model saved to {save_path}")

    # Get file size
    size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"Model size: {size_mb:.2f} MB")

    return traced_model


def export_onnx(model, save_path, input_size=224):
    """
    Export model to ONNX format.

    Args:
        model: Trained model
        save_path (str): Path to save ONNX model
        input_size (int): Input image size
    """
    print(f"\nExporting to ONNX...")

    # Create dummy input
    dummy_input = torch.randn(1, 3, input_size, input_size)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    print(f"ONNX model saved to {save_path}")

    # Get file size
    size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"Model size: {size_mb:.2f} MB")


def validate_exported_model(original_model, exported_path, format='torchscript', input_size=224):
    """
    Validate exported model by comparing outputs with original model.

    Args:
        original_model: Original PyTorch model
        exported_path (str): Path to exported model
        format (str): Export format ('torchscript' or 'onnx')
        input_size (int): Input image size
    """
    print(f"\nValidating exported model...")

    # Create test input
    test_input = torch.randn(1, 3, input_size, input_size)

    # Get original model output
    with torch.no_grad():
        original_output = original_model(test_input)

    # Load and run exported model
    if format == 'torchscript':
        loaded_model = torch.jit.load(exported_path)
        with torch.no_grad():
            exported_output = loaded_model(test_input)

        # Compare outputs
        max_diff = torch.max(torch.abs(original_output - exported_output)).item()
        print(f"Maximum difference: {max_diff:.2e}")

        if max_diff < 1e-5:
            print("Validation PASSED: Outputs match!")
        else:
            print("Validation WARNING: Outputs differ slightly")

    elif format == 'onnx':
        try:
            import onnxruntime as ort

            # Load ONNX model
            ort_session = ort.InferenceSession(exported_path)

            # Run inference
            ort_inputs = {ort_session.get_inputs()[0].name: test_input.numpy()}
            ort_outputs = ort_session.run(None, ort_inputs)

            # Compare outputs
            max_diff = np.max(np.abs(original_output.numpy() - ort_outputs[0]))
            print(f"Maximum difference: {max_diff:.2e}")

            if max_diff < 1e-5:
                print("Validation PASSED: Outputs match!")
            else:
                print("Validation WARNING: Outputs differ slightly")

        except ImportError:
            print("Warning: onnxruntime not installed, skipping ONNX validation")
            print("Install with: pip install onnxruntime")


def main(args):
    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, quantized=args.quantized)
    print("Model loaded successfully")

    # Create output directory
    output_dir = os.path.dirname(args.output) if os.path.dirname(args.output) else '.'
    os.makedirs(output_dir, exist_ok=True)

    # Export based on format
    if args.format == 'torchscript':
        exported_model = export_torchscript(model, args.output, input_size=args.input_size)

        # Validate
        if args.validate:
            validate_exported_model(model, args.output, format='torchscript', input_size=args.input_size)

    elif args.format == 'onnx':
        export_onnx(model, args.output, input_size=args.input_size)

        # Validate
        if args.validate:
            validate_exported_model(model, args.output, format='onnx', input_size=args.input_size)

    elif args.format == 'both':
        # Export to both formats
        base_path = os.path.splitext(args.output)[0]

        # TorchScript
        torchscript_path = base_path + '.pt'
        export_torchscript(model, torchscript_path, input_size=args.input_size)
        if args.validate:
            validate_exported_model(model, torchscript_path, format='torchscript', input_size=args.input_size)

        # ONNX
        onnx_path = base_path + '.onnx'
        export_onnx(model, onnx_path, input_size=args.input_size)
        if args.validate:
            validate_exported_model(model, onnx_path, format='onnx', input_size=args.input_size)

    print("\n" + "="*50)
    print("Export completed successfully!")
    print("="*50)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export MobileNetV2 model to deployment formats')

    # Model
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--quantized', action='store_true',
                        help='Model is quantized (INT8)')

    # Export settings
    parser.add_argument('--format', type=str, default='torchscript',
                        choices=['torchscript', 'onnx', 'both'],
                        help='Export format')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path for exported model')
    parser.add_argument('--input_size', type=int, default=224,
                        help='Input image size')

    # Validation
    parser.add_argument('--validate', action='store_true',
                        help='Validate exported model against original')

    args = parser.parse_args()
    main(args)
