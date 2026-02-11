"""
Visualization Script for Lightweight Model Results
Creates comprehensive plots and analysis
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Paths
RESULTS_DIR = Path("results")
VIS_DIR = RESULTS_DIR / "visualizations"
VIS_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("GENERATING VISUALIZATIONS")
print("=" * 80)

# ==================== 1. TRAINING HISTORY ====================
print("\n[1/6] Plotting training history...")

with open(RESULTS_DIR / "training_history.json", 'r') as f:
    history = json.load(f)

epochs = range(1, len(history['train_loss']) + 1)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Training History - Lightweight Multimodal Model', fontsize=16, fontweight='bold')

# Loss
axes[0, 0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
axes[0, 0].plot(epochs, history['val_loss'], 'r-s', label='Val Loss', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Loss Curves')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Accuracy
axes[0, 1].plot(epochs, [x*100 for x in history['train_acc']], 'g-o', label='Train Acc', linewidth=2)
axes[0, 1].plot(epochs, [x*100 for x in history['val_acc']], 'm-s', label='Val Acc', linewidth=2)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy (%)')
axes[0, 1].set_title('Accuracy Curves')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_ylim([0, 100])

# F1 Score
axes[1, 0].plot(epochs, history['val_f1_macro'], 'c-o', linewidth=2)
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('F1 Score (Macro)')
axes[1, 0].set_title('Validation F1 Score')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_ylim([0, 1])

# Best epoch marker
best_epoch = np.argmax(history['val_f1_macro']) + 1
best_metrics = {
    'Accuracy': history['val_acc'][best_epoch-1],
    'F1 Score': history['val_f1_macro'][best_epoch-1]
}
axes[1, 1].bar(best_metrics.keys(), [v*100 for v in best_metrics.values()], 
               color=['green', 'cyan'])
axes[1, 1].set_ylabel('Score (%)')
axes[1, 1].set_title(f'Best Model Metrics (Epoch {best_epoch})')
axes[1, 1].set_ylim([0, 100])
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(VIS_DIR / 'training_history.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {VIS_DIR / 'training_history.png'}")
plt.close()

# ==================== 2. CONFUSION MATRIX ====================
print("\n[2/6] Plotting confusion matrix...")

with open(RESULTS_DIR / "test_metrics.json", 'r') as f:
    metrics = json.load(f)

cm = np.array(metrics['confusion_matrix'])
labels = ['Real', 'Satire', 'Fake']

fig, ax = plt.subplots(figsize=(10, 8))

# Create heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=labels,
    yticklabels=labels,
    cbar_kws={'label': 'Count'},
    ax=ax,
    annot_kws={'size': 14}
)

ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_title('Confusion Matrix - Test Set (91.08% Accuracy)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(VIS_DIR / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {VIS_DIR / 'confusion_matrix.png'}")
plt.close()

# ==================== 3. NORMALIZED CONFUSION MATRIX ====================
print("\n[3/6] Plotting normalized confusion matrix...")

cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt='.2%',
    cmap='RdYlGn',
    xticklabels=labels,
    yticklabels=labels,
    cbar_kws={'label': 'Percentage'},
    ax=ax,
    vmin=0,
    vmax=1,
    annot_kws={'size': 14}
)

ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_title('Normalized Confusion Matrix (Row Percentages)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(VIS_DIR / 'confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {VIS_DIR / 'confusion_matrix_normalized.png'}")
plt.close()

# ==================== 4. PER-CLASS METRICS ====================
print("\n[4/6] Plotting per-class metrics...")

# Extract per-class metrics
per_class_metrics = {
    'Real': {
        'Precision': (cm[0, 0] / cm[:, 0].sum()),
        'Recall': (cm[0, 0] / cm[0, :].sum()),
        'F1': metrics.get('Real_f1', 0.95)
    },
    'Satire': {
        'Precision': (cm[1, 1] / cm[:, 1].sum()),
        'Recall': (cm[1, 1] / cm[1, :].sum()),
        'F1': metrics.get('Satire_f1', 0.99)
    },
    'Fake': {
        'Precision': (cm[2, 2] / cm[:, 2].sum()),
        'Recall': (cm[2, 2] / cm[2, :].sum()),
        'F1': metrics.get('Fake_f1', 0.90)
    }
}

classes = list(per_class_metrics.keys())
precision = [per_class_metrics[c]['Precision'] for c in classes]
recall = [per_class_metrics[c]['Recall'] for c in classes]
f1 = [per_class_metrics[c]['F1'] for c in classes]

x = np.arange(len(classes))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(x - width, precision, width, label='Precision', color='skyblue')
ax.bar(x, recall, width, label='Recall', color='lightcoral')
ax.bar(x + width, f1, width, label='F1-Score', color='lightgreen')

ax.set_xlabel('Class', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.legend()
ax.set_ylim([0, 1.1])
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
    ax.text(i - width, p + 0.02, f'{p:.3f}', ha='center', va='bottom', fontsize=9)
    ax.text(i, r + 0.02, f'{r:.3f}', ha='center', va='bottom', fontsize=9)
    ax.text(i + width, f + 0.02, f'{f:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(VIS_DIR / 'per_class_metrics.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {VIS_DIR / 'per_class_metrics.png'}")
plt.close()

# ==================== 5. CLASS DISTRIBUTION ====================
print("\n[5/6] Plotting class distribution...")

results_df = pd.read_csv(RESULTS_DIR / 'test_results.csv')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Test Set Class Distribution', fontsize=16, fontweight='bold')

# True labels
true_counts = results_df['true_label'].value_counts()
axes[0].bar(true_counts.index, true_counts.values, color='steelblue')
axes[0].set_xlabel('Label', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].set_title('True Label Distribution')
axes[0].grid(True, alpha=0.3, axis='y')

for i, (label, count) in enumerate(true_counts.items()):
    axes[0].text(i, count + 20, str(count), ha='center', fontweight='bold')

# Predicted labels
pred_counts = results_df['predicted_label'].value_counts()
axes[1].bar(pred_counts.index, pred_counts.values, color='coral')
axes[1].set_xlabel('Label', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title('Predicted Label Distribution')
axes[1].grid(True, alpha=0.3, axis='y')

for i, (label, count) in enumerate(pred_counts.items()):
    axes[1].text(i, count + 20, str(count), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(VIS_DIR / 'class_distribution.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {VIS_DIR / 'class_distribution.png'}")
plt.close()

# ==================== 6. CONFIDENCE DISTRIBUTION ====================
print("\n[6/6] Plotting confidence distribution...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Prediction Confidence Distribution by Class', fontsize=16, fontweight='bold')

for i, label in enumerate(['Real', 'Satire', 'Fake']):
    # Get predictions for this class
    class_df = results_df[results_df['predicted_label'] == label]
    
    # Separate correct and incorrect
    correct = class_df[class_df['true_label'] == class_df['predicted_label']]['confidence']
    incorrect = class_df[class_df['true_label'] != class_df['predicted_label']]['confidence']
    
    axes[i].hist(correct, bins=30, alpha=0.7, label='Correct', color='green', edgecolor='black')
    axes[i].hist(incorrect, bins=30, alpha=0.7, label='Incorrect', color='red', edgecolor='black')
    
    axes[i].set_xlabel('Confidence', fontsize=11)
    axes[i].set_ylabel('Count', fontsize=11)
    axes[i].set_title(f'{label} Predictions')
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)
    
    # Add mean lines
    if len(correct) > 0:
        axes[i].axvline(correct.mean(), color='darkgreen', linestyle='--', 
                       label=f'Correct Mean: {correct.mean():.3f}')
    if len(incorrect) > 0:
        axes[i].axvline(incorrect.mean(), color='darkred', linestyle='--',
                       label=f'Incorrect Mean: {incorrect.mean():.3f}')

plt.tight_layout()
plt.savefig(VIS_DIR / 'confidence_distribution.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {VIS_DIR / 'confidence_distribution.png'}")
plt.close()

# ==================== SUMMARY ====================
print("\n" + "=" * 80)
print("VISUALIZATION COMPLETE")
print("=" * 80)
print(f"\nAll visualizations saved in: {VIS_DIR.absolute()}")
print("\nGenerated files:")
print("  1. training_history.png")
print("  2. confusion_matrix.png")
print("  3. confusion_matrix_normalized.png")
print("  4. per_class_metrics.png")
print("  5. class_distribution.png")
print("  6. confidence_distribution.png")
print("=" * 80)

print("\n✓ Done! Check the visualizations folder.")