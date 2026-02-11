"""
Dataset for Lightweight Multimodal Model
Works with DeiT image processor and DistilBERT tokenizer
"""
import io
import requests
from pathlib import Path
from typing import Dict, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config_lightweight import Config


class FakedditDatasetLightweight(Dataset):
    """Dataset for lightweight multimodal model"""
    
    def __init__(
        self,
        data: Dict,
        image_processor,
        tokenizer,
        config: Config = Config,
        mode: str = 'train',
        max_samples: Optional[int] = None
    ):
        self.config = config
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.mode = mode
        
        # Extract data
        self.ids = data['id']
        self.texts = data['text']
        self.image_urls = data['image_url']
        self.labels = data['label']
        
        # Limit samples if specified
        if max_samples is not None:
            self.ids = self.ids[:max_samples]
            self.texts = self.texts[:max_samples]
            self.image_urls = self.image_urls[:max_samples]
            self.labels = self.labels[:max_samples]
        
        # Cache for images
        self.image_cache = {}
        
        # Placeholder image
        self.placeholder_image = Image.new('RGB', (224, 224), color='gray')
        
        print(f"  Created {mode} dataset with {len(self)} samples")
    
    def __len__(self) -> int:
        return len(self.ids)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single sample"""
        post_id = self.ids[idx]
        text = self.texts[idx]
        image_url = self.image_urls[idx]
        label = self.labels[idx]
        
        # Load and process image
        image = self._load_image(image_url, post_id)
        pixel_values = self.image_processor(
            images=image,
            return_tensors="pt"
        ).pixel_values.squeeze(0)
        
        # Clean and limit text
        text = text.strip() if text else "No text available"
        text = text[:500]  # Limit length
        
        return {
            'pixel_values': pixel_values,
            'text': text,
            'label': label,
            'post_id': post_id
        }
    
    def _load_image(self, image_url: str, post_id: str) -> Image.Image:
        """Load image from URL or cache"""
        if post_id in self.image_cache:
            return self.image_cache[post_id]
        
        try:
            if image_url and image_url.startswith('http'):
                response = requests.get(image_url, timeout=5)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content)).convert('RGB')
            else:
                image = self.placeholder_image
        except:
            image = self.placeholder_image
        
        # Cache
        if len(self.image_cache) < 1000:
            self.image_cache[post_id] = image
        
        return image


def create_dataloaders_lightweight(splits: Dict, image_processor, tokenizer, config: Config = Config):
    """Create DataLoaders for lightweight model"""
    
    print("\n" + "=" * 80)
    print("CREATING DATALOADERS")
    print("=" * 80)
    
    # Create datasets
    train_dataset = FakedditDatasetLightweight(
        splits['train'],
        image_processor,
        tokenizer,
        config,
        mode='train'
    )
    
    val_dataset = FakedditDatasetLightweight(
        splits['val'],
        image_processor,
        tokenizer,
        config,
        mode='val'
    )
    
    test_dataset = FakedditDatasetLightweight(
        splits['test'],
        image_processor,
        tokenizer,
        config,
        mode='test'
    )
    
    # Custom collate function
    def collate_fn(batch):
        """Collate batch with tokenization"""
        pixel_values = torch.stack([item['pixel_values'] for item in batch])
        texts = [item['text'] for item in batch]
        labels = torch.tensor([item['label'] for item in batch])
        post_ids = [item['post_id'] for item in batch]
        
        # Tokenize texts
        text_encoding = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=config.MAX_TEXT_LENGTH,
            return_tensors="pt"
        )
        
        return {
            'pixel_values': pixel_values,
            'input_ids': text_encoding['input_ids'],
            'attention_mask': text_encoding['attention_mask'],
            'labels': labels,
            'post_ids': post_ids
        }
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.TRAIN_BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    print(f"\n✓ DataLoaders created")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    print("=" * 80)
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }