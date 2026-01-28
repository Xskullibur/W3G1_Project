"""Training configuration parameters."""

TRAIN_CONFIG = {
    'batch_size': 32,
    'num_epochs': 30,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'optimizer': 'adam',
    'scheduler': 'step',
    'step_size': 10,
    'gamma': 0.1,
    'num_workers': 4,
    'early_stopping_patience': 10,
}
