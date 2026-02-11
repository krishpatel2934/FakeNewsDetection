"""
Configuration for Lightweight Multimodal Model
DeiT-tiny + DistilBERT
"""
from pathlib import Path

class Config:
    """Central configuration"""
    
    # ==================== PROJECT PATHS ====================
    PROJECT_ROOT = Path(__file__).parent.absolute()
    DATA_DIR = PROJECT_ROOT / "data"
    CACHE_DIR = DATA_DIR / "cache"
    CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
    RESULTS_DIR = PROJECT_ROOT / "results"
    LOGS_DIR = PROJECT_ROOT / "logs"
    
    for dir_path in [DATA_DIR, CACHE_DIR, CHECKPOINTS_DIR, RESULTS_DIR, LOGS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # ==================== DATASET CONFIGURATION ====================
    DATASET_NAME = "Fakeddit"
    SUBSET_SIZE = 30000
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    RANDOM_SEED = 42
    
    LABEL_MAPPING = {
        0: 0,  # True -> Real
        1: 1,  # Satire -> Satire
        2: 2, 3: 2, 4: 2, 5: 2  # All fake types -> Fake
    }
    
    LABEL_NAMES = {
        0: "Real",
        1: "Satire",
        2: "Fake"
    }
    
    NUM_CLASSES = 3
    
    # ==================== MODEL CONFIGURATION ====================
    # Vision: DeiT-tiny
    VISION_MODEL = "facebook/deit-tiny-patch16-224"
    
    # Text: DistilBERT
    TEXT_MODEL = "distilbert-base-uncased"
    
    # Precision
    USE_FP16 = False
    USE_BF16 = True
    
    # LoRA Configuration
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.1
    
    # ==================== TRAINING CONFIGURATION ====================
    TRAIN_BATCH_SIZE = 16  # Can use larger batch with smaller model
    EVAL_BATCH_SIZE = 16
    GRADIENT_ACCUMULATION_STEPS = 2
    
    # Learning rate
    LEARNING_RATE = 3e-4  # Good for small models
    WEIGHT_DECAY = 0.01
    WARMUP_RATIO = 0.1
    
    NUM_EPOCHS = 15
    
    OPTIMIZER = "adamw_torch"
    LR_SCHEDULER_TYPE = "cosine"
    MAX_GRAD_NORM = 1.0
    
    GRADIENT_CHECKPOINTING = False
    
    # ==================== DATALOADER CONFIGURATION ====================
    NUM_WORKERS = 0
    PIN_MEMORY = True
    
    # ==================== TEXT CONFIGURATION ====================
    MAX_TEXT_LENGTH = 128  # Reduced for efficiency
    
    # ==================== EVALUATION CONFIGURATION ====================
    EVAL_STRATEGY = "epoch"
    SAVE_STRATEGY = "epoch"
    SAVE_TOTAL_LIMIT = 3
    LOAD_BEST_MODEL_AT_END = True
    METRIC_FOR_BEST_MODEL = "f1_macro"
    GREATER_IS_BETTER = True
    
    LOGGING_STEPS = 50
    
    EARLY_STOPPING_PATIENCE = 5
    EARLY_STOPPING_THRESHOLD = 0.001
    
    # ==================== HARDWARE CONFIGURATION ====================
    TARGET_VRAM_GB = 6  # Much lower!
    MAX_VRAM_GB = 17
    DEVICE = "cuda"
    
    @classmethod
    def get_effective_batch_size(cls):
        return cls.TRAIN_BATCH_SIZE * cls.GRADIENT_ACCUMULATION_STEPS
    
    @classmethod
    def print_config(cls):
        print("=" * 80)
        print("LIGHTWEIGHT MULTIMODAL CONFIGURATION")
        print("=" * 80)
        print(f"\nArchitecture:")
        print(f"  Vision: DeiT-tiny (5M params)")
        print(f"  Text: DistilBERT (66M params)")
        print(f"  Trainable: ~2-3M params with LoRA")
        print(f"\nDataset: {cls.SUBSET_SIZE:,} samples")
        print(f"  Train/Val/Test: {cls.TRAIN_RATIO}/{cls.VAL_RATIO}/{cls.TEST_RATIO}")
        print(f"\nTraining:")
        print(f"  Batch Size: {cls.TRAIN_BATCH_SIZE}")
        print(f"  Gradient Accumulation: {cls.GRADIENT_ACCUMULATION_STEPS}")
        print(f"  Effective Batch Size: {cls.get_effective_batch_size()}")
        print(f"  Learning Rate: {cls.LEARNING_RATE}")
        print(f"  Epochs: {cls.NUM_EPOCHS}")
        print(f"  Precision: {'BF16' if cls.USE_BF16 else 'FP16' if cls.USE_FP16 else 'FP32'}")
        print(f"\nExpected VRAM: ~{cls.TARGET_VRAM_GB} GB")
        print("=" * 80)