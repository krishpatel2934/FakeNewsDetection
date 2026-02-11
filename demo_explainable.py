"""
FIXED: Interactive Demo - Explainable Fake News Detection
Compatible with both llava_explainer.py versions

Usage:
    python demo_explainable.py --image path/to/image.jpg --text "Post text here"
"""
import torch
import argparse
from PIL import Image
from pathlib import Path
import time
from datetime import datetime

from config_lightweight import Config
from model_lightweight import MultimodalFakeNewsDetector, load_processors
from llava_explainer import LLaVAExplainer


def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(title.center(80))
    print("=" * 80)


def print_section(title):
    """Print formatted section"""
    print("\n" + "-" * 80)
    print(title)
    print("-" * 80)


def demo_single_prediction(image_path: str, text: str, config: Config = Config):
    """
    Run complete pipeline on a single input
    
    Args:
        image_path: Path to image file
        text: Post text content
        config: Configuration object
    """
    print_header("EXPLAINABLE FAKE NEWS DETECTION - DEMO")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    
    # ==================== LOAD MODELS ====================
    print_section("[1/4] Loading Models")
    
    # Load classifier
    print("\nLoading classifier...")
    checkpoint_path = config.CHECKPOINTS_DIR / 'best'
    
    if not checkpoint_path.exists():
        print(f"✗ Error: Checkpoint not found at {checkpoint_path}")
        print("\nPlease train the model first:")
        print("  python train_lightweight.py")
        return
    
    classifier = MultimodalFakeNewsDetector.load_pretrained(
        str(checkpoint_path),
        config
    )
    classifier = classifier.to(device)
    classifier.eval()
    print("  ✓ Classifier loaded (DeiT-tiny + DistilBERT)")
    
    # Load processors
    image_processor, tokenizer = load_processors(config)
    print("  ✓ Processors loaded")
    
    # Load LLaVA - FIXED: use correct parameter name
    print("\nLoading LLaVA explainer...")
    try:
        # Try with load_4bit parameter (newer version)
        explainer = LLaVAExplainer(
            model_path="liuhaotian/llava-v1.5-7b",
            device=device,
            load_4bit=True
        )
    except TypeError:
        # Fallback to load_in_4bit (older version)
        explainer = LLaVAExplainer(
            model_path="liuhaotian/llava-v1.5-7b",
            load_in_4bit=True,
            device=device
        )
    
    print("  ✓ LLaVA loaded (7B params, 4-bit)")
    
    # ==================== LOAD INPUT ====================
    print_section("[2/4] Processing Input")
    
    # Load image
    print(f"\nImage: {image_path}")
    try:
        image = Image.open(image_path).convert('RGB')
        print(f"  ✓ Image loaded: {image.size}")
    except Exception as e:
        print(f"  ✗ Error loading image: {e}")
        return
    
    # Display text
    print(f"\nText: \"{text}\"")
    print(f"  Length: {len(text)} characters")
    
    # ==================== STAGE 1: CLASSIFICATION ====================
    print_section("[3/4] Stage 1: Classification")
    
    start_time = time.time()
    
    # Process image
    pixel_values = image_processor(
        images=image,
        return_tensors="pt"
    ).pixel_values.to(device)
    
    # Tokenize text
    encoding = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=config.MAX_TEXT_LENGTH,
        return_tensors="pt"
    ).to(device)
    
    # Predict
    with torch.no_grad():
        logits = classifier(
            pixel_values,
            encoding['input_ids'],
            encoding['attention_mask']
        )
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(logits, dim=1)
    
    # Format prediction
    label = config.LABEL_NAMES[pred.item()]
    confidence = probs[0, pred.item()].item()
    
    classification_time = time.time() - start_time
    
    print(f"\nClassification Result:")
    print(f"  Prediction: {label}")
    print(f"  Confidence: {confidence*100:.2f}%")
    print(f"\nProbability Distribution:")
    print(f"  Real:   {probs[0, 0].item()*100:6.2f}%")
    print(f"  Satire: {probs[0, 1].item()*100:6.2f}%")
    print(f"  Fake:   {probs[0, 2].item()*100:6.2f}%")
    print(f"\nProcessing time: {classification_time:.3f} seconds")
    
    # ==================== STAGE 2: EXPLANATION ====================
    print_section("[4/4] Stage 2: Explanation Generation")
    
    print("\nGenerating natural language explanation...")
    print("(This may take a few seconds...)")
    
    start_time = time.time()
    
    explanation_result = explainer.generate_explanation(
        image=image,
        text=text,
        prediction=label,
        confidence=confidence,
        max_new_tokens=512
    )
    
    explanation_time = time.time() - start_time
    
    print(f"\n✓ Explanation generated")
    print(f"Processing time: {explanation_time:.3f} seconds")
    
    # ==================== FINAL OUTPUT ====================
    print_header("FINAL OUTPUT")
    
    print("\n" + "▼" * 40)
    print("\n📊 CLASSIFICATION:")
    print(f"   Label: {label}")
    print(f"   Confidence: {confidence*100:.2f}%")
    
    print("\n💡 EXPLANATION:")
    print()
    # Format explanation with indentation
    explanation_text = explanation_result.get('explanation', 'No explanation generated')
    explanation_lines = explanation_text.split('\n')
    for line in explanation_lines:
        print(f"   {line}")
    
    print("\n" + "▲" * 40)
    
    # ==================== PERFORMANCE SUMMARY ====================
    print_header("PERFORMANCE SUMMARY")
    
    total_time = classification_time + explanation_time
    
    print(f"\nClassification: {classification_time:.3f}s")
    print(f"Explanation:    {explanation_time:.3f}s")
    print(f"{'─' * 30}")
    print(f"Total:          {total_time:.3f}s")
    
    print(f"\nMemory Usage:")
    if device == 'cuda':
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
    
    # ==================== SAVE OPTION ====================
    print_header("SAVE RESULTS")
    
    save_option = input("\nSave results to file? (y/n): ")
    
    if save_option.lower() == 'y':
        output_dir = config.RESULTS_DIR / "demo_outputs"
        output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = output_dir / f"demo_{timestamp}.txt"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("EXPLAINABLE FAKE NEWS DETECTION - DEMO OUTPUT\n")
            f.write("=" * 80 + "\n")
            f.write(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"\nInput:\n")
            f.write(f"  Image: {image_path}\n")
            f.write(f"  Text: {text}\n")
            f.write(f"\nClassification:\n")
            f.write(f"  Prediction: {label}\n")
            f.write(f"  Confidence: {confidence*100:.2f}%\n")
            f.write(f"  Probabilities:\n")
            f.write(f"    Real:   {probs[0, 0].item()*100:.2f}%\n")
            f.write(f"    Satire: {probs[0, 1].item()*100:.2f}%\n")
            f.write(f"    Fake:   {probs[0, 2].item()*100:.2f}%\n")
            f.write(f"\nExplanation:\n")
            f.write(explanation_text)
            f.write(f"\n\nPerformance:\n")
            f.write(f"  Classification time: {classification_time:.3f}s\n")
            f.write(f"  Explanation time: {explanation_time:.3f}s\n")
            f.write(f"  Total time: {total_time:.3f}s\n")
        
        print(f"\n✓ Results saved to: {output_file}")
    
    # Cleanup
    print("\nCleaning up...")
    del classifier
    explainer.cleanup()
    torch.cuda.empty_cache()
    
    print("\n✓ Demo complete!")
    print("=" * 80)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Demo: Explainable Fake News Detection'
    )
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to image file'
    )
    parser.add_argument(
        '--text',
        type=str,
        required=True,
        help='Post text content'
    )
    
    args = parser.parse_args()
    
    # Run demo
    demo_single_prediction(args.image, args.text)


if __name__ == "__main__":
    main()