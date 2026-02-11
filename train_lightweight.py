"""
Main Training Script - Lightweight Multimodal Model
DeiT-tiny + DistilBERT for Fake News Detection

Usage:
    python train_lightweight.py
"""
import torch
import random
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config_lightweight import Config
from dataset_preparation_BALANCED import prepare_dataset
from dataset_lightweight import create_dataloaders_lightweight
from model_lightweight import MultimodalFakeNewsDetector, load_processors
from trainer_lightweight import LightweightTrainer


def set_seed(seed: int):
    """Set random seeds"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_gpu():
    """Check GPU"""
    if torch.cuda.is_available():
        print("\n" + "=" * 80)
        print("GPU INFORMATION")
        print("=" * 80)
        print(f"  CUDA: Yes")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  Total VRAM: {total_memory:.2f} GB")
        
        torch.cuda.empty_cache()
        
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        print(f"  Allocated: {allocated:.2f} GB")
        print("=" * 80)
        
        return 'cuda'
    else:
        print("\n⚠ WARNING: CUDA not available!")
        return 'cpu'


def main():
    """Main training function"""
    print("\n" + "=" * 80)
    print("LIGHTWEIGHT MULTIMODAL FAKE NEWS DETECTION")
    print("DeiT-tiny + DistilBERT")
    print("=" * 80)
    
    # Print config
    Config.print_config()
    
    # Set seed
    set_seed(Config.RANDOM_SEED)
    print(f"\n✓ Random seed: {Config.RANDOM_SEED}")
    
    # Check GPU
    device = check_gpu()
    
    # Step 1: Prepare dataset
    print("\n" + "=" * 80)
    print("STEP 1: DATASET PREPARATION")
    print("=" * 80)
    
    splits = prepare_dataset(balance_strategy='oversample')
    
    # Step 2: Load processors
    print("\n" + "=" * 80)
    print("STEP 2: LOADING PROCESSORS")
    print("=" * 80)
    
    image_processor, tokenizer = load_processors(Config)
    
    # Step 3: Create DataLoaders
    print("\n" + "=" * 80)
    print("STEP 3: CREATING DATALOADERS")
    print("=" * 80)
    
    dataloaders = create_dataloaders_lightweight(
        splits,
        image_processor,
        tokenizer,
        Config
    )
    
    # Step 4: Initialize model
    print("\n" + "=" * 80)
    print("STEP 4: INITIALIZING MODEL")
    print("=" * 80)
    
    model = MultimodalFakeNewsDetector(Config)
    
    # Check memory
    from model_lightweight import get_model_memory_footprint
    model_memory = get_model_memory_footprint(model)
    print(f"\nModel memory footprint: {model_memory:.2f} GB")
    
    # Step 5: Initialize trainer
    print("\n" + "=" * 80)
    print("STEP 5: INITIALIZING TRAINER")
    print("=" * 80)
    
    trainer = LightweightTrainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        config=Config,
        device=device
    )
    
    # Step 6: Train
    print("\n" + "=" * 80)
    print("STEP 6: TRAINING")
    print("=" * 80)
    print("\nStarting training...")
    print("Press Ctrl+C to stop\n")
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted")
        print("Saving checkpoint...")
        trainer.save_checkpoint('interrupted')
        print("✓ Checkpoint saved")
    except Exception as e:
        print(f"\n\n✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETED")
    print("=" * 80)
    print(f"\n  Best epoch: {trainer.best_epoch + 1}")
    print(f"  Best F1: {trainer.best_val_f1:.4f}")
    print(f"\n  Checkpoints: {Config.CHECKPOINTS_DIR}")
    print(f"  Results: {Config.RESULTS_DIR}")
    print("\n" + "=" * 80)
    print("\nNext steps:")
    print("  1. Run: python test_lightweight.py")
    print("  2. Check results in results/")
    print("=" * 80)


if __name__ == "__main__":
    main()