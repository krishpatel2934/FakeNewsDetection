"""
Test Script - Lightweight Multimodal Model

Usage:
    python test_lightweight.py
"""
import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config_lightweight import Config
from dataset_preparation_BALANCED import prepare_dataset
from dataset_lightweight import create_dataloaders_lightweight
from model_lightweight import MultimodalFakeNewsDetector, load_processors


@torch.no_grad()
def test_model(model, test_loader, config, device):
    """Test the model"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_post_ids = []
    
    print("\n" + "=" * 80)
    print("TESTING MODEL")
    print("=" * 80)
    
    progress_bar = tqdm(test_loader, desc="Testing")
    
    for batch in progress_bar:
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        post_ids = batch['post_ids']
        
        # Forward pass
        logits = model(pixel_values, input_ids, attention_mask)
        
        # Get predictions and probabilities
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.float().cpu().numpy())
        all_post_ids.extend(post_ids)
    
    # Calculate metrics
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        confusion_matrix, classification_report
    )
    
    preds = np.array(all_preds)
    labels = np.array(all_labels)
    probs = np.array(all_probs)
    
    metrics = {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro'),
        'f1_weighted': f1_score(labels, preds, average='weighted'),
        'precision': precision_score(labels, preds, average='macro'),
        'recall': recall_score(labels, preds, average='macro'),
        'confusion_matrix': confusion_matrix(labels, preds).tolist()
    }
    
    # Print results
    print("\n" + "=" * 80)
    print("TEST RESULTS")
    print("=" * 80)
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  F1 (Macro): {metrics['f1_macro']:.4f}")
    print(f"  F1 (Weighted): {metrics['f1_weighted']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    
    print(f"\nPer-Class Metrics:")
    for i, name in config.LABEL_NAMES.items():
        mask = labels == i
        if mask.sum() > 0:
            class_acc = (preds[mask] == labels[mask]).mean()
            class_f1 = f1_score(labels[mask], preds[mask], labels=[i], average='micro')
            print(f"  {name}:")
            print(f"    Accuracy: {class_acc:.4f}")
            print(f"    F1: {class_f1:.4f}")
    
    print(f"\nConfusion Matrix:")
    cm = metrics['confusion_matrix']
    label_names = list(config.LABEL_NAMES.values())
    
    print(f"  {'':10} " + " ".join([f"{name:10}" for name in label_names]))
    for i, row in enumerate(cm):
        print(f"  {label_names[i]:10} " + " ".join([f"{val:10}" for val in row]))
    
    print("=" * 80)
    
    # Create results DataFrame
    results_df = pd.DataFrame({
        'post_id': all_post_ids,
        'true_label': [config.LABEL_NAMES[l] for l in labels],
        'predicted_label': [config.LABEL_NAMES[p] for p in preds],
        'confidence': [probs[i, preds[i]] for i in range(len(preds))],
        'prob_real': probs[:, 0],
        'prob_satire': probs[:, 1],
        'prob_fake': probs[:, 2],
    })
    
    return metrics, results_df


def main():
    """Main test function"""
    print("\n" + "=" * 80)
    print("TESTING LIGHTWEIGHT MULTIMODAL MODEL")
    print("=" * 80)
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    # Load dataset
    print("\n[1/4] Loading test data...")
    splits = prepare_dataset(balance_strategy='oversample')
    
    # Load processors
    print("\n[2/4] Loading processors...")
    image_processor, tokenizer = load_processors(Config)
    
    # Create dataloader
    print("\n[3/4] Creating test dataloader...")
    dataloaders = create_dataloaders_lightweight(
        splits,
        image_processor,
        tokenizer,
        Config
    )
    test_loader = dataloaders['test']
    
    # Load model
    print("\n[4/4] Loading trained model...")
    checkpoint_path = Config.CHECKPOINTS_DIR / 'best'
    
    if not checkpoint_path.exists():
        print(f"\n✗ Error: Checkpoint not found at {checkpoint_path}")
        print("\nPlease train the model first:")
        print("  python train_lightweight.py")
        return
    
    model = MultimodalFakeNewsDetector.load_pretrained(str(checkpoint_path), Config)
    model = model.to(device)
    print(f"  ✓ Model loaded from {checkpoint_path}")
    
    # Test
    metrics, results_df = test_model(model, test_loader, Config, device)
    
    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)
    
    # Save metrics
    import json
    metrics_path = Config.RESULTS_DIR / 'test_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics: {metrics_path}")
    
    # Save predictions
    results_path = Config.RESULTS_DIR / 'test_results.csv'
    results_df.to_csv(results_path, index=False)
    print(f"  ✓ Predictions: {results_path}")
    
    # Save examples
    examples_path = Config.RESULTS_DIR / 'example_predictions.txt'
    with open(examples_path, 'w',encoding='utf-8') as f:
        f.write("EXAMPLE PREDICTIONS\n")
        f.write("=" * 80 + "\n\n")
        
        for i in range(min(20, len(results_df))):
            row = results_df.iloc[i]
            correct = "✓" if row['true_label'] == row['predicted_label'] else "✗"
            
            f.write(f"Example {i + 1}: {correct}\n")
            f.write(f"  True: {row['true_label']}\n")
            f.write(f"  Predicted: {row['predicted_label']}\n")
            f.write(f"  Confidence: {row['confidence']:.4f}\n")
            f.write(f"  Probabilities: Real={row['prob_real']:.3f}, Satire={row['prob_satire']:.3f}, Fake={row['prob_fake']:.3f}\n")
            f.write("\n" + "-" * 80 + "\n\n")
    
    print(f"  ✓ Examples: {examples_path}")
    
    print("=" * 80)
    print("\n✓ Testing complete!")
    print(f"\nFinal Results:")
    print(f"  Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  F1 Score: {metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()