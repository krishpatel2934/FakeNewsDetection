"""
Batch Explanation Generator
Processes entire test set and generates explanations for all predictions

This script:
1. Loads your trained classifier
2. Loads LLaVA explainer
3. Processes test set sequentially
4. Saves explanations to JSON

Runtime: ~4 hours for 5000 samples
"""
import torch
import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from PIL import Image
import io
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from config_lightweight import Config
from model_lightweight import MultimodalFakeNewsDetector, load_processors
from dataset_preparation_BALANCED import prepare_dataset
from llava_explainer import LLaVAExplainer


class BatchExplainer:
    """Batch explanation generator"""
    
    def __init__(self, config: Config = Config):
        self.config = config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Output paths
        self.output_dir = config.RESULTS_DIR / "explanations"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.results = []
        
        print("=" * 80)
        print("BATCH EXPLANATION GENERATOR")
        print("=" * 80)
        print(f"\nDevice: {self.device}")
        print(f"Output directory: {self.output_dir}")
        print("=" * 80)
    
    def load_models(self):
        """Load both classifier and explainer"""
        print("\n[1/3] Loading Classifier Model...")
        
        # Load your trained model
        checkpoint_path = self.config.CHECKPOINTS_DIR / 'best'
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.classifier = MultimodalFakeNewsDetector.load_pretrained(
            str(checkpoint_path),
            self.config
        )
        self.classifier = self.classifier.to(self.device)
        self.classifier.eval()
        print("  ✓ Classifier loaded")
        
        # Load processors
        self.image_processor, self.tokenizer = load_processors(self.config)
        print("  ✓ Processors loaded")
        
        print("\n[2/3] Loading LLaVA Explainer...")
        try:
            # Try with load_4bit parameter (newer version)
            self.explainer = LLaVAExplainer(
                model_path="liuhaotian/llava-v1.5-7b",
                device=self.device,
                load_4bit=True
            )
            print("  ✓ LLaVA loaded (via load_4bit)")
        except TypeError:
            # Fallback to load_in_4bit (older version)
            self.explainer = LLaVAExplainer(
                model_path="liuhaotian/llava-v1.5-7b",
                device=self.device,
                load_in_4bit=True
            )
            print("  ✓ LLaVA loaded (via load_in_4bit)")
    
    def load_test_data(self, max_samples: int = None):
        """Load test dataset"""
        print("\n[3/3] Loading Test Data...")
        
        # Load splits
        splits = prepare_dataset(balance_strategy='oversample')
        
        # Get test data
        self.test_data = splits['test']
        
        # Limit samples if specified
        if max_samples:
            print(f"  Limiting to {max_samples} samples for testing")
            for key in self.test_data:
                self.test_data[key] = self.test_data[key][:max_samples]
        
        self.num_samples = len(self.test_data['id'])
        print(f"  ✓ Loaded {self.num_samples} test samples")
    
    def load_image(self, image_url: str) -> Image.Image:
        """Load image from URL"""
        try:
            if image_url and image_url.startswith('http'):
                response = requests.get(image_url, timeout=5)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content)).convert('RGB')
            else:
                # Placeholder
                image = Image.new('RGB', (224, 224), color='gray')
        except:
            # Placeholder on error
            image = Image.new('RGB', (224, 224), color='gray')
        
        return image
    
    def predict_single(self, image: Image.Image, text: str) -> dict:
        """Get prediction from classifier"""
        # Process image
        pixel_values = self.image_processor(
            images=image,
            return_tensors="pt"
        ).pixel_values.to(self.device)
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.config.MAX_TEXT_LENGTH,
            return_tensors="pt"
        ).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.classifier(
                pixel_values,
                encoding['input_ids'],
                encoding['attention_mask']
            )
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(logits, dim=1)
        
        # Format output
        label = self.config.LABEL_NAMES[pred.item()]
        confidence = probs[0, pred.item()].item()
        
        return {
            'label': label,
            'label_id': pred.item(),
            'confidence': confidence,
            'probabilities': {
                'Real': probs[0, 0].item(),
                'Satire': probs[0, 1].item(),
                'Fake': probs[0, 2].item()
            }
        }
    
    def process_single_sample(self, idx: int) -> dict:
        """Process a single sample through both models"""
        # Get data
        post_id = self.test_data['id'][idx]
        text = self.test_data['text'][idx]
        image_url = self.test_data['image_url'][idx]
        true_label = self.test_data['label'][idx]
        
        # Load image
        image = self.load_image(image_url)
        
        # Stage 1: Classification
        prediction = self.predict_single(image, text)
        
        # Stage 2: Explanation
        # FIXED: Handle return values safely
        try:
            explanation_result = self.explainer.generate_explanation(
                image=image,
                text=text,
                prediction=prediction['label'],
                confidence=prediction['confidence'],
                max_new_tokens=512
            )
            
            # Use .get() to safely access keys regardless of version
            explanation_text = explanation_result.get('explanation', '')
            tokens_generated = explanation_result.get('tokens_generated', 0)
            
        except Exception as e:
            print(f"\n⚠ Explainer Error: {e}")
            explanation_text = f"Error generating explanation: {str(e)}"
            tokens_generated = 0
        
        # Combine results
        result = {
            'post_id': post_id,
            'input': {
                'text': text,
                'image_url': image_url,
                'has_valid_image': image_url.startswith('http') if image_url else False
            },
            'ground_truth': {
                'label': self.config.LABEL_NAMES[true_label],
                'label_id': true_label
            },
            'classification': prediction,
            'explanation': {
                'text': explanation_text,
                'tokens_generated': tokens_generated
            },
            'correctness': {
                'is_correct': prediction['label_id'] == true_label,
                'predicted': prediction['label'],
                'actual': self.config.LABEL_NAMES[true_label]
            }
        }
        
        return result
    
    def process_batch(self, start_idx: int = 0, batch_size: int = 100):
        """Process samples in batches with checkpointing"""
        print("\n" + "=" * 80)
        print("PROCESSING TEST SET")
        print("=" * 80)
        
        total_samples = self.num_samples
        processed = start_idx
        
        progress_bar = tqdm(
            range(start_idx, total_samples),
            desc="Generating explanations",
            initial=start_idx,
            total=total_samples
        )
        
        for idx in progress_bar:
            try:
                # Process sample
                result = self.process_single_sample(idx)
                self.results.append(result)
                processed += 1
                
                # Update progress bar
                accuracy = sum(1 for r in self.results if r['correctness']['is_correct']) / len(self.results)
                progress_bar.set_postfix({
                    'accuracy': f'{accuracy*100:.2f}%',
                    'processed': processed
                })
                
                # Save checkpoint every batch_size samples
                if processed % batch_size == 0:
                    self.save_checkpoint(processed)
                
                # Clear CUDA cache periodically
                if idx % 10 == 0:
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"\n⚠ Error processing sample {idx}: {e}")
                # Save error info
                self.results.append({
                    'post_id': self.test_data['id'][idx],
                    'error': str(e),
                    'index': idx
                })
                continue
        
        print(f"\n✓ Processing complete: {processed}/{total_samples} samples")
    
    def save_checkpoint(self, processed: int):
        """Save checkpoint during processing"""
        checkpoint_path = self.output_dir / f'checkpoint_{processed}.json'
        
        with open(checkpoint_path, 'w') as f:
            json.dump({
                'processed': processed,
                'total': self.num_samples,
                'results': self.results,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
        
        print(f"\n  ✓ Checkpoint saved: {processed}/{self.num_samples} samples")
    
    def save_results(self):
        """Save final results"""
        print("\n" + "=" * 80)
        print("SAVING RESULTS")
        print("=" * 80)
        
        # Save full results
        results_path = self.output_dir / 'test_explanations.json'
        with open(results_path, 'w') as f:
            json.dump({
                'metadata': {
                    'total_samples': self.num_samples,
                    'processed': len(self.results),
                    'timestamp': datetime.now().isoformat(),
                    'model': {
                        'classifier': 'DeiT-tiny + DistilBERT',
                        'explainer': 'LLaVA-1.5-7B-4bit'
                    }
                },
                'results': self.results
            }, f, indent=2)
        
        print(f"  ✓ Full results: {results_path}")
        
        # Save sample explanations (for quick review)
        sample_explanations = self.results[:50]  # First 50
        sample_path = self.output_dir / 'sample_explanations.txt'
        
        with open(sample_path, 'w', encoding='utf-8') as f:
            f.write("SAMPLE EXPLANATIONS\n")
            f.write("=" * 80 + "\n\n")
            
            for i, result in enumerate(sample_explanations, 1):
                correct = "✓" if result.get('correctness', {}).get('is_correct') else "✗"
                
                f.write(f"Sample {i}: {correct}\n")
                f.write(f"Post ID: {result.get('post_id', 'N/A')}\n")
                f.write(f"Text: {result.get('input', {}).get('text', 'N/A')[:100]}...\n")
                f.write(f"True Label: {result.get('ground_truth', {}).get('label', 'N/A')}\n")
                f.write(f"Predicted: {result.get('classification', {}).get('label', 'N/A')} ")
                f.write(f"({result.get('classification', {}).get('confidence', 0)*100:.1f}%)\n")
                f.write(f"\nExplanation:\n{result.get('explanation', {}).get('text', 'N/A')}\n")
                f.write("\n" + "-" * 80 + "\n\n")
        
        print(f"  ✓ Sample explanations: {sample_path}")
        
        # Save statistics
        self.save_statistics()
    
    def save_statistics(self):
        """Save explanation statistics"""
        stats = {
            'total_samples': len(self.results),
            'correct_predictions': sum(1 for r in self.results if r.get('correctness', {}).get('is_correct')),
            'accuracy': sum(1 for r in self.results if r.get('correctness', {}).get('is_correct')) / len(self.results) if self.results else 0,
            'avg_confidence': sum(r.get('classification', {}).get('confidence', 0) for r in self.results) / len(self.results) if self.results else 0,
            'avg_explanation_length': sum(len(r.get('explanation', {}).get('text', '')) for r in self.results) / len(self.results) if self.results else 0,
            'avg_tokens_generated': sum(r.get('explanation', {}).get('tokens_generated', 0) for r in self.results) / len(self.results) if self.results else 0
        }
        
        stats_path = self.output_dir / 'explanation_statistics.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"  ✓ Statistics: {stats_path}")
        
        # Print summary
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"  Total samples: {stats['total_samples']}")
        print(f"  Accuracy: {stats['accuracy']*100:.2f}%")
        print(f"  Avg confidence: {stats['avg_confidence']*100:.2f}%")
        print(f"  Avg explanation length: {stats['avg_explanation_length']:.0f} characters")
        print(f"  Avg tokens generated: {stats['avg_tokens_generated']:.0f}")
        print("=" * 80)


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate explanations for test set')
    parser.add_argument('--max-samples', type=int, default=None,
                      help='Maximum samples to process (for testing)')
    parser.add_argument('--start-idx', type=int, default=0,
                      help='Start index (for resuming)')
    parser.add_argument('--batch-size', type=int, default=100,
                      help='Checkpoint frequency')
    
    args = parser.parse_args()
    
    # Create batch explainer
    explainer = BatchExplainer()
    
    # Load models and data
    explainer.load_models()
    explainer.load_test_data(max_samples=args.max_samples)
    
    # Process
    explainer.process_batch(
        start_idx=args.start_idx,
        batch_size=args.batch_size
    )
    
    # Save results
    explainer.save_results()
    
    print("\n✓ Batch explanation generation complete!")
    print(f"\nResults saved in: {explainer.output_dir}")


if __name__ == "__main__":
    main()