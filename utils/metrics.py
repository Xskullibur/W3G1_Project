"""Evaluation metrics and visualization utilities."""

import json
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt


def calculate_metrics(y_true, y_pred, y_probs=None):
    """
    Calculate comprehensive evaluation metrics.

    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
        y_probs (array-like, optional): Prediction probabilities for ROC-AUC

    Returns:
        dict: Dictionary containing all metrics
    """
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Calculate basic metrics
    accuracy = accuracy_score(y_true, y_pred)

    # Calculate per-class and macro metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        'accuracy': float(accuracy),
        'precision_class_0': float(precision[0]),
        'precision_class_1': float(precision[1]),
        'precision_macro': float(precision_macro),
        'recall_class_0': float(recall[0]),
        'recall_class_1': float(recall[1]),
        'recall_macro': float(recall_macro),
        'f1_class_0': float(f1[0]),
        'f1_class_1': float(f1[1]),
        'f1_macro': float(f1_macro),
        'support_class_0': int(support[0]),
        'support_class_1': int(support[1]),
        'confusion_matrix': cm.tolist()
    }

    # Calculate ROC-AUC if probabilities are provided
    if y_probs is not None:
        y_probs = np.array(y_probs)
        if len(y_probs.shape) == 2:
            # Use probability of positive class
            y_probs_positive = y_probs[:, 1]
        else:
            y_probs_positive = y_probs

        try:
            roc_auc = roc_auc_score(y_true, y_probs_positive)
            metrics['roc_auc'] = float(roc_auc)
        except Exception as e:
            print(f"Could not calculate ROC-AUC: {e}")

    return metrics


def plot_confusion_matrix(cm, class_names, save_path=None, normalize=False):
    """
    Plot confusion matrix.

    Args:
        cm (array-like): Confusion matrix
        class_names (list): List of class names
        save_path (str, optional): Path to save the plot
        normalize (bool): Whether to normalize the confusion matrix
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = 'Normalized Confusion Matrix'
    else:
        fmt = 'd'
        title = 'Confusion Matrix'

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    # Set ticks and labels
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title=title,
           ylabel='True label',
           xlabel='Predicted label')

    # Rotate the tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.close()


def plot_roc_curve(y_true, y_probs, save_path=None):
    """
    Plot ROC curve.

    Args:
        y_true (array-like): True labels
        y_probs (array-like): Prediction probabilities
        save_path (str, optional): Path to save the plot
    """
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = roc_auc_score(y_true, y_probs)

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")

    plt.close()


def save_metrics_report(metrics, save_path):
    """
    Save metrics to JSON file.

    Args:
        metrics (dict): Metrics dictionary
        save_path (str): Path to save JSON file
    """
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {save_path}")


def print_metrics(metrics):
    """
    Print metrics in a formatted way.

    Args:
        metrics (dict): Metrics dictionary
    """
    print("\n" + "="*50)
    print("EVALUATION METRICS")
    print("="*50)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"\nPrecision (Class 0): {metrics['precision_class_0']:.4f}")
    print(f"Precision (Class 1): {metrics['precision_class_1']:.4f}")
    print(f"Precision (Macro):   {metrics['precision_macro']:.4f}")
    print(f"\nRecall (Class 0): {metrics['recall_class_0']:.4f}")
    print(f"Recall (Class 1): {metrics['recall_class_1']:.4f}")
    print(f"Recall (Macro):   {metrics['recall_macro']:.4f}")
    print(f"\nF1-Score (Class 0): {metrics['f1_class_0']:.4f}")
    print(f"F1-Score (Class 1): {metrics['f1_class_1']:.4f}")
    print(f"F1-Score (Macro):   {metrics['f1_macro']:.4f}")

    if 'roc_auc' in metrics:
        print(f"\nROC-AUC: {metrics['roc_auc']:.4f}")

    print(f"\nSupport (Class 0): {metrics['support_class_0']}")
    print(f"Support (Class 1): {metrics['support_class_1']}")

    print("\nConfusion Matrix:")
    cm = np.array(metrics['confusion_matrix'])
    print(cm)
    print("="*50 + "\n")


if __name__ == "__main__":
    # Test metrics calculation
    y_true = [0, 1, 1, 0, 1, 0, 1, 1]
    y_pred = [0, 1, 1, 0, 0, 0, 1, 1]
    y_probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.8, 0.2],
                        [0.6, 0.4], [0.7, 0.3], [0.1, 0.9], [0.2, 0.8]])

    metrics = calculate_metrics(y_true, y_pred, y_probs)
    print_metrics(metrics)
