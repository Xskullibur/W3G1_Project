import torch
import torch.nn as nn
from torch.quantization import QuantStub, DeQuantStub
from .mobilenetv2 import MobileNetV2Binary


class QuantizableMobileNetV2Binary(nn.Module):
    """
    Quantization-aware wrapper for MobileNetV2Binary.

    This wrapper adds QuantStub/DeQuantStub and handles module fusion
    for efficient quantized inference.

    Args:
        fp32_model (MobileNetV2Binary): Pre-trained FP32 model
    """

    def __init__(self, fp32_model):
        super(QuantizableMobileNetV2Binary, self).__init__()

        # Quantization stubs
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

        # Copy the FP32 model
        self.model = fp32_model.model

    def forward(self, x):
        """
        Forward pass with quantization stubs.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 224, 224)

        Returns:
            torch.Tensor: Logits of shape (batch_size, 2)
        """
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x

    def fuse_model(self):
        """
        Fuse Conv-BatchNorm-ReLU modules for quantization.

        MobileNetV2 has a specific structure with inverted residual blocks.
        We need to fuse the modules in the features and classifier.
        """
        # Fuse modules in the features
        # MobileNetV2 structure: features[0] is initial conv block
        # features[1-18] are InvertedResidual blocks

        # Initial conv block: Conv2d, BatchNorm2d, ReLU6
        torch.quantization.fuse_modules(
            self.model.features[0],
            [['0', '1', '2']],  # Conv-BN-ReLU6
            inplace=True
        )

        # Fuse inverted residual blocks
        for i in range(1, len(self.model.features)):
            block = self.model.features[i]
            if hasattr(block, 'conv'):
                # Each InvertedResidual has a conv module (sequential)
                # The structure varies based on whether expansion is used

                # Try to fuse based on the block structure
                try:
                    # Typical pattern: [Conv-BN-ReLU, Conv-BN-ReLU, Conv-BN]
                    if len(block.conv) >= 3:
                        # First layer (expansion): Conv-BN-ReLU
                        if len(block.conv[0]) == 3:
                            torch.quantization.fuse_modules(
                                block.conv,
                                [['0.0', '0.1', '0.2']],
                                inplace=True
                            )
                        # Second layer (depthwise): Conv-BN-ReLU
                        conv_idx = 1 if len(block.conv[0]) == 3 else 0
                        if len(block.conv) > conv_idx and len(block.conv[conv_idx]) == 3:
                            torch.quantization.fuse_modules(
                                block.conv,
                                [[f'{conv_idx}.0', f'{conv_idx}.1', f'{conv_idx}.2']],
                                inplace=True
                            )
                        # Third layer (projection): Conv-BN (no ReLU)
                        proj_idx = 2 if len(block.conv[0]) == 3 else 1
                        if len(block.conv) > proj_idx and len(block.conv[proj_idx]) >= 2:
                            torch.quantization.fuse_modules(
                                block.conv,
                                [[f'{proj_idx}.0', f'{proj_idx}.1']],
                                inplace=True
                            )
                except Exception as e:
                    # Skip blocks that don't match expected pattern
                    print(f"Skipping fusion for block {i}: {e}")

        print("Model fusion completed")

    def prepare_qat(self, backend='fbgemm'):
        """
        Prepare model for Quantization-Aware Training.

        Args:
            backend (str): Quantization backend ('fbgemm' for x86, 'qnnpack' for ARM)
        """
        # Set the backend
        torch.backends.quantized.engine = backend

        # Set qconfig for QAT
        self.qconfig = torch.quantization.get_default_qat_qconfig(backend)

        # Prepare the model for QAT
        torch.quantization.prepare_qat(self, inplace=True)
        print(f"Model prepared for QAT with backend: {backend}")

    def convert_to_quantized(self):
        """
        Convert the QAT model to fully quantized INT8 model.

        Must be called after QAT training is complete.
        """
        self.eval()
        torch.quantization.convert(self, inplace=True)
        print("Model converted to INT8 quantized")


if __name__ == "__main__":
    # Test the quantizable model
    from mobilenetv2 import MobileNetV2Binary

    # Create FP32 model
    fp32_model = MobileNetV2Binary(pretrained=False)

    # Wrap in quantizable wrapper
    qmodel = QuantizableMobileNetV2Binary(fp32_model)

    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    output = qmodel(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Test fusion
    qmodel.fuse_model()

    # Test QAT preparation
    qmodel.prepare_qat(backend='fbgemm')
    print("QAT preparation successful")
