"""Model configuration parameters."""

MODEL_CONFIG = {
    'architecture': 'mobilenetv2',
    'num_classes': 2,
    'pretrained': True,
    'input_size': 224,
    'dropout': 0.2,
    'freeze_backbone_epochs': 5,
}

QUANTIZATION_CONFIG = {
    'backend': 'fbgemm',  # Use 'qnnpack' for ARM devices
    'qat_epochs': 10,
    'qat_learning_rate': 1e-5,
    'observer': 'minmax',
}
