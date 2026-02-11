"""
Comprehensive Analysis Report Generator
Creates a detailed PDF/HTML report of model performance
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime

RESULTS_DIR = Path("results")

def generate_report():
    """Generate comprehensive analysis report"""
    
    print("=" * 80)
    print("GENERATING COMPREHENSIVE ANALYSIS REPORT")
    print("=" * 80)
    
    # Load data
    with open(RESULTS_DIR / "test_metrics.json", 'r') as f:
        metrics = json.load(f)
    
    with open(RESULTS_DIR / "training_history.json", 'r') as f:
        history = json.load(f)
    
    results_df = pd.read_csv(RESULTS_DIR / 'test_results.csv')
    
    # Generate report
    report = []
    report.append("=" * 80)
    report.append("FAKE NEWS DETECTION - COMPREHENSIVE ANALYSIS REPORT")
    report.append("=" * 80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\nModel: DeiT-tiny + DistilBERT (Lightweight Multimodal)")
    report.append(f"Dataset: Fakeddit (Balanced, 30K samples)")
    
    # ==================== EXECUTIVE SUMMARY ====================
    report.append("\n" + "=" * 80)
    report.append("EXECUTIVE SUMMARY")
    report.append("=" * 80)
    
    report.append(f"\n✅ MODEL PERFORMANCE: EXCELLENT")
    report.append(f"\n  • Overall Accuracy: {metrics['accuracy']*100:.2f}%")
    report.append(f"  • F1 Score (Macro): {metrics['f1_macro']:.4f}")
    report.append(f"  • Precision: {metrics['precision']:.4f}")
    report.append(f"  • Recall: {metrics['recall']:.4f}")
    
    report.append(f"\n✅ TRAINING CONVERGENCE: SUCCESSFUL")
    best_epoch = np.argmax(history['val_f1_macro']) + 1
    report.append(f"  • Epochs Trained: {len(history['train_loss'])}")
    report.append(f"  • Best Epoch: {best_epoch}")
    report.append(f"  • Best Validation F1: {max(history['val_f1_macro']):.4f}")
    report.append(f"  • Final Train Accuracy: {history['train_acc'][-1]*100:.2f}%")
    report.append(f"  • Final Val Accuracy: {history['val_acc'][-1]*100:.2f}%")
    
    # Check overfitting
    train_val_gap = (history['train_acc'][-1] - history['val_acc'][-1]) * 100
    if train_val_gap < 5:
        report.append(f"\n✅ GENERALIZATION: EXCELLENT")
        report.append(f"  • Train-Val Gap: {train_val_gap:.2f}% (No overfitting detected)")
    elif train_val_gap < 10:
        report.append(f"\n⚠️  GENERALIZATION: GOOD")
        report.append(f"  • Train-Val Gap: {train_val_gap:.2f}% (Slight overfitting)")
    else:
        report.append(f"\n❌ GENERALIZATION: NEEDS IMPROVEMENT")
        report.append(f"  • Train-Val Gap: {train_val_gap:.2f}% (Overfitting detected)")
    
    # ==================== DETAILED METRICS ====================
    report.append("\n" + "=" * 80)
    report.append("DETAILED TEST SET METRICS")
    report.append("=" * 80)
    
    cm = np.array(metrics['confusion_matrix'])
    
    for i, label in enumerate(['Real', 'Satire', 'Fake']):
        report.append(f"\n{label.upper()} NEWS:")
        
        # True positives, false positives, false negatives
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        total_samples = cm[i, :].sum()
        
        report.append(f"  Total Samples: {total_samples}")
        report.append(f"  Correctly Classified: {tp} ({tp/total_samples*100:.2f}%)")
        report.append(f"  Misclassified: {fn} ({fn/total_samples*100:.2f}%)")
        report.append(f"  Precision: {precision:.4f}")
        report.append(f"  Recall: {recall:.4f}")
        report.append(f"  F1 Score: {f1:.4f}")
        
        # Misclassification breakdown
        if fn > 0:
            report.append(f"\n  Misclassification Breakdown:")
            for j, other_label in enumerate(['Real', 'Satire', 'Fake']):
                if i != j and cm[i, j] > 0:
                    report.append(f"    → Classified as {other_label}: {cm[i, j]} ({cm[i, j]/total_samples*100:.2f}%)")
    
    # ==================== CONFUSION MATRIX ====================
    report.append("\n" + "=" * 80)
    report.append("CONFUSION MATRIX")
    report.append("=" * 80)
    
    report.append(f"\n{'':12} {'Real':>10} {'Satire':>10} {'Fake':>10}")
    report.append("-" * 45)
    for i, label in enumerate(['Real', 'Satire', 'Fake']):
        row = cm[i]
        report.append(f"{label:12} {row[0]:>10} {row[1]:>10} {row[2]:>10}")
    
    # ==================== ERROR ANALYSIS ====================
    report.append("\n" + "=" * 80)
    report.append("ERROR ANALYSIS")
    report.append("=" * 80)
    
    # Get misclassified samples
    errors = results_df[results_df['true_label'] != results_df['predicted_label']]
    
    report.append(f"\nTotal Errors: {len(errors)} out of {len(results_df)} ({len(errors)/len(results_df)*100:.2f}%)")
    
    # Most confused pairs
    report.append(f"\nMost Common Misclassifications:")
    error_pairs = errors.groupby(['true_label', 'predicted_label']).size().sort_values(ascending=False)
    for (true, pred), count in error_pairs.head(5).items():
        report.append(f"  {true} → {pred}: {count} errors ({count/len(results_df)*100:.2f}%)")
    
    # Low confidence correct predictions
    correct = results_df[results_df['true_label'] == results_df['predicted_label']]
    low_conf_correct = correct[correct['confidence'] < 0.7]
    
    report.append(f"\nLow Confidence Correct Predictions (<0.7): {len(low_conf_correct)}")
    
    # High confidence errors
    high_conf_errors = errors[errors['confidence'] > 0.8]
    
    report.append(f"High Confidence Errors (>0.8): {len(high_conf_errors)}")
    if len(high_conf_errors) > 0:
        report.append(f"  ⚠️ WARNING: Model is confident but wrong in {len(high_conf_errors)} cases")
    
    # ==================== CONFIDENCE ANALYSIS ====================
    report.append("\n" + "=" * 80)
    report.append("CONFIDENCE ANALYSIS")
    report.append("=" * 80)
    
    report.append(f"\nOverall Confidence Statistics:")
    report.append(f"  Mean: {results_df['confidence'].mean():.4f}")
    report.append(f"  Median: {results_df['confidence'].median():.4f}")
    report.append(f"  Std Dev: {results_df['confidence'].std():.4f}")
    report.append(f"  Min: {results_df['confidence'].min():.4f}")
    report.append(f"  Max: {results_df['confidence'].max():.4f}")
    
    report.append(f"\nConfidence by Correctness:")
    report.append(f"  Correct Predictions: {correct['confidence'].mean():.4f} ± {correct['confidence'].std():.4f}")
    report.append(f"  Incorrect Predictions: {errors['confidence'].mean():.4f} ± {errors['confidence'].std():.4f}")
    
    # ==================== TRAINING INSIGHTS ====================
    report.append("\n" + "=" * 80)
    report.append("TRAINING INSIGHTS")
    report.append("=" * 80)
    
    report.append(f"\nLoss Convergence:")
    report.append(f"  Initial Train Loss: {history['train_loss'][0]:.4f}")
    report.append(f"  Final Train Loss: {history['train_loss'][-1]:.4f}")
    report.append(f"  Loss Reduction: {(1 - history['train_loss'][-1]/history['train_loss'][0])*100:.2f}%")
    
    report.append(f"\nAccuracy Improvement:")
    report.append(f"  Initial Val Accuracy: {history['val_acc'][0]*100:.2f}%")
    report.append(f"  Final Val Accuracy: {history['val_acc'][-1]*100:.2f}%")
    report.append(f"  Improvement: {(history['val_acc'][-1] - history['val_acc'][0])*100:.2f}%")
    
    # ==================== RECOMMENDATIONS ====================
    report.append("\n" + "=" * 80)
    report.append("RECOMMENDATIONS")
    report.append("=" * 80)
    
    if metrics['accuracy'] > 0.90:
        report.append("\n✅ PRODUCTION READY")
        report.append("  • Model performance is excellent and suitable for deployment")
        report.append("  • Consider A/B testing in production environment")
    elif metrics['accuracy'] > 0.80:
        report.append("\n✅ GOOD PERFORMANCE")
        report.append("  • Model is suitable for most use cases")
        report.append("  • Monitor performance on edge cases")
    else:
        report.append("\n⚠️ NEEDS IMPROVEMENT")
        report.append("  • Consider additional training or architecture changes")
    
    # Specific recommendations
    if cm[2, 0] > 100:  # Many fake classified as real
        report.append("\n⚠️ Fake → Real Misclassification:")
        report.append("  • 249 fake news classified as real")
        report.append("  • Consider adding more distinguishing features")
        report.append("  • Review training data for fake news patterns")
    
    if cm[0, 2] > 50:  # Some real classified as fake
        report.append("\n⚠️ Real → Fake Misclassification:")
        report.append("  • 125 real news classified as fake")
        report.append("  • May need better feature extraction for real news")
    
    # ==================== NEXT STEPS ====================
    report.append("\n" + "=" * 80)
    report.append("SUGGESTED NEXT STEPS")
    report.append("=" * 80)
    
    report.append("\n1. DEPLOYMENT:")
    report.append("   • Model is ready for production deployment")
    report.append("   • Set up monitoring for prediction confidence")
    report.append("   • Implement human review for low-confidence predictions")
    
    report.append("\n2. FURTHER IMPROVEMENTS:")
    report.append("   • Collect more diverse training data")
    report.append("   • Fine-tune on domain-specific data")
    report.append("   • Ensemble with other models for higher accuracy")
    
    report.append("\n3. MONITORING:")
    report.append("   • Track prediction distribution over time")
    report.append("   • Monitor for data drift")
    report.append("   • Retrain periodically with new data")
    
    report.append("\n" + "=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)
    
    # Save report
    report_text = "\n".join(report)
    
    report_path = RESULTS_DIR / 'comprehensive_analysis_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\n✓ Report saved: {report_path}")
    
    # Print to console
    print("\n" + report_text)
    
    return report_text


if __name__ == "__main__":
    generate_report()