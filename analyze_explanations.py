"""
Explanation Analysis
Analyzes generated explanations for quality, agreement, and patterns

Run after batch_explain.py
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

from config_lightweight import Config


class ExplanationAnalyzer:
    """Analyze generated explanations"""
    
    def __init__(self, config: Config = Config):
        self.config = config
        self.results_dir = config.RESULTS_DIR / "explanations"
        
        # Load explanations
        self.load_explanations()
    
    def load_explanations(self):
        """Load explanation results"""
        explanations_path = self.results_dir / "test_explanations.json"
        
        if not explanations_path.exists():
            raise FileNotFoundError(
                f"Explanations not found at {explanations_path}\n"
                "Please run: python batch_explain.py"
            )
        
        print("=" * 80)
        print("LOADING EXPLANATIONS")
        print("=" * 80)
        
        with open(explanations_path, 'r') as f:
            data = json.load(f)
        
        self.metadata = data['metadata']
        self.results = data['results']
        
        print(f"\n✓ Loaded {len(self.results)} explanations")
        print(f"  Timestamp: {self.metadata['timestamp']}")
        print("=" * 80)
    
    def analyze_lengths(self):
        """Analyze explanation lengths"""
        print("\n" + "=" * 80)
        print("EXPLANATION LENGTH ANALYSIS")
        print("=" * 80)
        
        lengths = [len(r['explanation']['text']) for r in self.results if 'explanation' in r]
        
        print(f"\nCharacter counts:")
        print(f"  Mean: {np.mean(lengths):.0f}")
        print(f"  Median: {np.median(lengths):.0f}")
        print(f"  Std: {np.std(lengths):.0f}")
        print(f"  Min: {np.min(lengths)}")
        print(f"  Max: {np.max(lengths)}")
        
        # Word counts
        word_counts = [len(r['explanation']['text'].split()) for r in self.results if 'explanation' in r]
        
        print(f"\nWord counts:")
        print(f"  Mean: {np.mean(word_counts):.0f}")
        print(f"  Median: {np.median(word_counts):.0f}")
        
        return lengths, word_counts
    
    def analyze_agreement(self):
        """Analyze agreement between classifier and explanations"""
        print("\n" + "=" * 80)
        print("CLASSIFIER-EXPLANATION AGREEMENT")
        print("=" * 80)
        
        # Check for keyword agreement
        agreements = []
        
        for r in self.results:
            if 'explanation' not in r or 'classification' not in r:
                continue
            
            predicted_label = r['classification']['label'].lower()
            explanation_text = r['explanation']['text'].lower()
            
            # Simple keyword check
            has_keyword = predicted_label in explanation_text
            agreements.append(has_keyword)
        
        agreement_rate = sum(agreements) / len(agreements) if agreements else 0
        
        print(f"\nKeyword Agreement Rate: {agreement_rate*100:.2f}%")
        print(f"  Explanations mentioning predicted label: {sum(agreements)}/{len(agreements)}")
        
        return agreement_rate
    
    def analyze_correctness_correlation(self):
        """Analyze if explanation quality differs for correct vs incorrect predictions"""
        print("\n" + "=" * 80)
        print("CORRECTNESS CORRELATION")
        print("=" * 80)
        
        correct_lengths = []
        incorrect_lengths = []
        
        for r in self.results:
            if 'correctness' not in r or 'explanation' not in r:
                continue
            
            length = len(r['explanation']['text'])
            
            if r['correctness']['is_correct']:
                correct_lengths.append(length)
            else:
                incorrect_lengths.append(length)
        
        print(f"\nExplanation lengths:")
        print(f"  Correct predictions: {np.mean(correct_lengths):.0f} ± {np.std(correct_lengths):.0f} chars")
        print(f"  Incorrect predictions: {np.mean(incorrect_lengths):.0f} ± {np.std(incorrect_lengths):.0f} chars")
        
        # Statistical test
        from scipy import stats
        if len(correct_lengths) > 0 and len(incorrect_lengths) > 0:
            t_stat, p_value = stats.ttest_ind(correct_lengths, incorrect_lengths)
            print(f"\n  T-test p-value: {p_value:.4f}")
            if p_value < 0.05:
                print(f"  ✓ Significant difference (p < 0.05)")
            else:
                print(f"  ✗ No significant difference")
    
    def analyze_per_class(self):
        """Analyze explanations per class"""
        print("\n" + "=" * 80)
        print("PER-CLASS ANALYSIS")
        print("=" * 80)
        
        class_data = {label: [] for label in self.config.LABEL_NAMES.values()}
        
        for r in self.results:
            if 'classification' not in r or 'explanation' not in r:
                continue
            
            label = r['classification']['label']
            explanation = r['explanation']['text']
            
            class_data[label].append({
                'length': len(explanation),
                'words': len(explanation.split()),
                'correct': r.get('correctness', {}).get('is_correct', False)
            })
        
        print()
        for label, data in class_data.items():
            if not data:
                continue
            
            lengths = [d['length'] for d in data]
            correct = [d for d in data if d['correct']]
            
            print(f"{label}:")
            print(f"  Count: {len(data)}")
            print(f"  Avg length: {np.mean(lengths):.0f} chars")
            print(f"  Accuracy: {len(correct)/len(data)*100:.2f}%")
            print()
    
    def find_common_patterns(self):
        """Find common patterns in explanations"""
        print("\n" + "=" * 80)
        print("COMMON PATTERNS")
        print("=" * 80)
        
        # Common starting phrases
        starts = []
        for r in self.results:
            if 'explanation' not in r:
                continue
            text = r['explanation']['text'].strip()
            if text:
                # Get first sentence
                first_sent = text.split('.')[0]
                if len(first_sent) < 100:
                    starts.append(first_sent[:50])
        
        print("\nMost common explanation starts:")
        for start, count in Counter(starts).most_common(5):
            print(f"  {count}x: \"{start}...\"")
        
        # Common keywords
        all_words = []
        for r in self.results:
            if 'explanation' not in r:
                continue
            words = r['explanation']['text'].lower().split()
            # Filter out common words
            filtered = [w for w in words if len(w) > 4 and w.isalpha()]
            all_words.extend(filtered)
        
        print("\nMost common keywords:")
        for word, count in Counter(all_words).most_common(10):
            print(f"  {count}x: {word}")
    
    def generate_samples(self, num_samples: int = 10):
        """Generate sample explanations for manual review"""
        print("\n" + "=" * 80)
        print(f"GENERATING {num_samples} SAMPLE EXPLANATIONS")
        print("=" * 80)
        
        # Get diverse samples
        samples = []
        
        # Correct predictions
        correct = [r for r in self.results if r.get('correctness', {}).get('is_correct')]
        samples.extend(np.random.choice(correct, min(num_samples//2, len(correct)), replace=False))
        
        # Incorrect predictions
        incorrect = [r for r in self.results if not r.get('correctness', {}).get('is_correct')]
        samples.extend(np.random.choice(incorrect, min(num_samples//2, len(incorrect)), replace=False))
        
        output_path = self.results_dir / "manual_review_samples.txt"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("EXPLANATION SAMPLES FOR MANUAL REVIEW\n")
            f.write("=" * 80 + "\n\n")
            
            for i, sample in enumerate(samples, 1):
                correct = "✓" if sample.get('correctness', {}).get('is_correct') else "✗"
                
                f.write(f"Sample {i}: {correct}\n")
                f.write(f"Post ID: {sample.get('post_id', 'N/A')}\n")
                f.write(f"Text: {sample.get('input', {}).get('text', 'N/A')[:100]}...\n")
                f.write(f"\nTrue Label: {sample.get('ground_truth', {}).get('label', 'N/A')}\n")
                f.write(f"Predicted: {sample.get('classification', {}).get('label', 'N/A')} ")
                f.write(f"({sample.get('classification', {}).get('confidence', 0)*100:.1f}%)\n")
                f.write(f"\nExplanation:\n")
                f.write(sample.get('explanation', {}).get('text', 'N/A'))
                f.write("\n\n" + "=" * 80 + "\n\n")
        
        print(f"\n✓ Samples saved to: {output_path}")
    
    def create_visualizations(self):
        """Create visualization plots"""
        print("\n" + "=" * 80)
        print("CREATING VISUALIZATIONS")
        print("=" * 80)
        
        vis_dir = self.results_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        
        # 1. Length distribution
        lengths = [len(r['explanation']['text']) for r in self.results if 'explanation' in r]
        
        plt.figure(figsize=(10, 6))
        plt.hist(lengths, bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Explanation Length (characters)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Explanation Lengths')
        plt.grid(True, alpha=0.3)
        plt.savefig(vis_dir / 'explanation_lengths.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: explanation_lengths.png")
        
        # 2. Length by correctness
        correct_lengths = [len(r['explanation']['text']) for r in self.results 
                          if 'explanation' in r and r.get('correctness', {}).get('is_correct')]
        incorrect_lengths = [len(r['explanation']['text']) for r in self.results 
                            if 'explanation' in r and not r.get('correctness', {}).get('is_correct')]
        
        plt.figure(figsize=(10, 6))
        plt.boxplot([correct_lengths, incorrect_lengths], labels=['Correct', 'Incorrect'])
        plt.ylabel('Explanation Length (characters)')
        plt.title('Explanation Length by Prediction Correctness')
        plt.grid(True, alpha=0.3)
        plt.savefig(vis_dir / 'length_by_correctness.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: length_by_correctness.png")
        
        print(f"\nAll visualizations saved in: {vis_dir}")
    
    def generate_report(self):
        """Generate comprehensive report"""
        print("\n" + "=" * 80)
        print("GENERATING COMPREHENSIVE REPORT")
        print("=" * 80)
        
        # Run all analyses
        lengths, word_counts = self.analyze_lengths()
        agreement_rate = self.analyze_agreement()
        self.analyze_correctness_correlation()
        self.analyze_per_class()
        self.find_common_patterns()
        
        # Save summary
        summary = {
            'total_explanations': len(self.results),
            'avg_length_chars': float(np.mean(lengths)),
            'avg_length_words': float(np.mean(word_counts)),
            'keyword_agreement_rate': float(agreement_rate),
            'timestamp': self.metadata['timestamp']
        }
        
        summary_path = self.results_dir / 'analysis_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Summary saved to: {summary_path}")
        
        # Generate samples
        self.generate_samples(num_samples=20)
        
        # Create visualizations
        self.create_visualizations()
        
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE")
        print("=" * 80)


def main():
    """Main function"""
    analyzer = ExplanationAnalyzer()
    analyzer.generate_report()


if __name__ == "__main__":
    main()