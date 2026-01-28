import torch
import torch.nn as nn
from torchvision import models


class MobileNetV2Binary(nn.Module):
    """
    MobileNetV2-based binary classifier for human detection.

    Args:
        pretrained (bool): Load ImageNet pre-trained weights
        freeze_features (bool): Freeze backbone weights
        dropout (float): Dropout probability before final classifier
    """

    def __init__(self, pretrained=True, freeze_features=False, dropout=0.2):
        super(MobileNetV2Binary, self).__init__()

        # Load pre-trained MobileNetV2
        self.model = models.mobilenet_v2(pretrained=pretrained)

        # Get the input features for the classifier
        in_features = self.model.classifier[1].in_features  # 1280

        # Replace classifier for binary classification
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 2)  # Binary: human/no_human
        )

        # Optionally freeze the feature extractor
        if freeze_features:
            self.freeze_backbone()

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 224, 224)

        Returns:
            torch.Tensor: Logits of shape (batch_size, 2)
        """
        return self.model(x)

    def freeze_backbone(self):
        """Freeze all feature extraction layers."""
        for param in self.model.features.parameters():
            param.requires_grad = False
        print("Backbone frozen - only training classifier")

    def unfreeze_backbone(self):
        """Unfreeze all feature extraction layers."""
        for param in self.model.features.parameters():
            param.requires_grad = True
        print("Backbone unfrozen - training all layers")

    def get_num_trainable_params(self):
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_num_total_params(self):
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    # Test the model
    model = MobileNetV2Binary(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Trainable parameters: {model.get_num_trainable_params():,}")
    print(f"Total parameters: {model.get_num_total_params():,}")
