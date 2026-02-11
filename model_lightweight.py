"""
NEW ARCHITECTURE: DeiT-tiny + DistilBERT for Fake News Detection
Lightweight, efficient, and suitable for 30K samples
"""
import torch
import torch.nn as nn
from transformers import (
    DeiTImageProcessor, 
    DeiTModel,
    DistilBertTokenizer,
    DistilBertModel
)
from peft import LoraConfig, get_peft_model, TaskType
import warnings
warnings.filterwarnings('ignore')

from config_lightweight import Config


class MultimodalFakeNewsDetector(nn.Module):
    """
    Lightweight Multimodal Architecture:
    - Vision: DeiT-tiny (5M params)
    - Text: DistilBERT (66M params)
    - Total trainable with LoRA: ~2-3M params
    """
    
    def __init__(self, config: Config = Config):
        super().__init__()
        self.config = config
        
        print("\n" + "=" * 80)
        print("LOADING LIGHTWEIGHT MULTIMODAL MODEL")
        print("=" * 80)
        
        # Determine dtype
        if config.USE_BF16:
            self.dtype = torch.bfloat16
            print("  Using BF16 precision")
        elif config.USE_FP16:
            self.dtype = torch.float16
            print("  Using FP16 precision")
        else:
            self.dtype = torch.float32
            print("  Using FP32 precision")
        
        # ==================== VISION ENCODER ====================
        print("\n[1/4] Loading Vision Encoder (DeiT-tiny)...")
        self.vision_encoder = DeiTModel.from_pretrained(
            "facebook/deit-tiny-patch16-224",
            torch_dtype=self.dtype,
            use_safetensors = True
        )
        vision_hidden_size = self.vision_encoder.config.hidden_size  # 192
        print(f"  ✓ DeiT-tiny loaded (hidden_size: {vision_hidden_size})")
        
        # Freeze vision encoder (we'll only train the projection)
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        print("  ✓ Vision encoder frozen")
        
        # ==================== TEXT ENCODER ====================
        print("\n[2/4] Loading Text Encoder (DistilBERT)...")
        self.text_encoder = DistilBertModel.from_pretrained(
            "distilbert-base-uncased",
            torch_dtype=self.dtype,
            use_safetensors = True
        )
        text_hidden_size = self.text_encoder.config.hidden_size  # 768
        print(f"  ✓ DistilBERT loaded (hidden_size: {text_hidden_size})")
        
        # Apply LoRA to text encoder
        self._apply_lora_to_text_encoder()
        
        # ==================== FUSION LAYER ====================
        print("\n[3/4] Creating Fusion Layers...")
        
        # Project vision features to match text dimension
        self.vision_projection = nn.Sequential(
            nn.Linear(vision_hidden_size, text_hidden_size),
            nn.LayerNorm(text_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Attention-based fusion
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=text_hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(text_hidden_size * 2, text_hidden_size),
            nn.LayerNorm(text_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        print("  ✓ Fusion layers created")
        
        # ==================== CLASSIFICATION HEAD ====================
        print("\n[4/4] Creating Classification Head...")
        
        self.classifier = nn.Sequential(
            nn.Linear(text_hidden_size, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, config.NUM_CLASSES)
        )
        
        print("  ✓ Classification head created")
        
        # ==================== FIX: ALIGN DATA TYPES ====================
        print(f"\n[Aligning] Converting custom layers to {self.dtype}...")
        # Cast custom layers to match the encoder precision (BF16/FP16/FP32)
        self.vision_projection = self.vision_projection.to(self.dtype)
        self.fusion_attention = self.fusion_attention.to(self.dtype)
        self.fusion_layer = self.fusion_layer.to(self.dtype)
        self.classifier = self.classifier.to(self.dtype)
        print("  ✓ Custom layers converted")
        # =============================================================
        
        # Print parameter statistics
        self._print_parameter_stats()
        
        print("=" * 80)
    
    def _apply_lora_to_text_encoder(self):
        """Apply LoRA to text encoder"""
        print("  Applying LoRA to DistilBERT...")
        
        lora_config = LoraConfig(
            r=self.config.LORA_R,
            lora_alpha=self.config.LORA_ALPHA,
            target_modules=["q_lin", "v_lin"],  # DistilBERT attention layers
            lora_dropout=self.config.LORA_DROPOUT,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION
        )
        
        self.text_encoder = get_peft_model(self.text_encoder, lora_config)
        print(f"    LoRA Config: r={self.config.LORA_R}, alpha={self.config.LORA_ALPHA}")
        print("    ✓ LoRA applied to DistilBERT")
    
    def _print_parameter_stats(self):
        """Print parameter statistics"""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        
        print(f"\n  Parameter Statistics:")
        print(f"    Total params: {total:,}")
        print(f"    Trainable params: {trainable:,}")
        print(f"    Trainable %: {100 * trainable / total:.2f}%")
        
        # Memory estimate
        memory_gb = (trainable * 4) / (1024**3)  # 4 bytes per float32 param
        print(f"    Estimated trainable memory: {memory_gb:.2f} GB")
    
    def forward(self, pixel_values, input_ids, attention_mask):
        """
        Forward pass
        
        Args:
            pixel_values: Image tensors [batch_size, 3, 224, 224]
            input_ids: Text token IDs [batch_size, seq_len]
            attention_mask: Text attention mask [batch_size, seq_len]
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
        """
        batch_size = pixel_values.size(0)
        
        # ==================== VISION FEATURES ====================
        with torch.no_grad():
            vision_outputs = self.vision_encoder(pixel_values=pixel_values)
            # Use CLS token
            vision_features = vision_outputs.last_hidden_state[:, 0, :]  # [batch, 192]
        
        # Project to text dimension
        vision_projected = self.vision_projection(vision_features)  # [batch, 768]
        vision_projected = vision_projected.unsqueeze(1)  # [batch, 1, 768]
        
        # ==================== TEXT FEATURES ====================
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.last_hidden_state  # [batch, seq_len, 768]
        text_cls = text_features[:, 0, :]  # [batch, 768]
        
        # ==================== FUSION ====================
        # Cross-attention: text attends to vision
        fused_features, _ = self.fusion_attention(
            query=text_features,
            key=vision_projected,
            value=vision_projected
        )
        fused_cls = fused_features[:, 0, :]  # [batch, 768]
        
        # Concatenate text and fused features
        combined = torch.cat([text_cls, fused_cls], dim=1)  # [batch, 1536]
        
        # Final fusion
        fused = self.fusion_layer(combined)  # [batch, 768]
        
        # ==================== CLASSIFICATION ====================
        logits = self.classifier(fused)  # [batch, num_classes]
        
        return logits
    
    def save_pretrained(self, save_path: str):
        """Save model"""
        import os
        os.makedirs(save_path, exist_ok=True)
        torch.save(self.state_dict(), f"{save_path}/pytorch_model.bin")
        
        # Save config
        config_dict = {
            'num_classes': self.config.NUM_CLASSES,
            'lora_r': self.config.LORA_R,
            'lora_alpha': self.config.LORA_ALPHA
        }
        import json
        with open(f"{save_path}/config.json", 'w') as f:
            json.dump(config_dict, f)
    
    @classmethod
    def load_pretrained(cls, load_path: str, config: Config):
        """Load model"""
        model = cls(config)
        state_dict = torch.load(f"{load_path}/pytorch_model.bin")
        model.load_state_dict(state_dict)
        return model


def load_processors(config: Config = Config):
    """Load image and text processors"""
    print("\n" + "=" * 80)
    print("LOADING PROCESSORS")
    print("=" * 80)
    
    # Image processor
    print("\n[1/2] Loading Image Processor (DeiT)...")
    image_processor = DeiTImageProcessor.from_pretrained("facebook/deit-tiny-patch16-224")
    print("  ✓ DeiT image processor loaded")
    
    # Text tokenizer
    print("\n[2/2] Loading Text Tokenizer (DistilBERT)...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    print("  ✓ DistilBERT tokenizer loaded")
    
    print("=" * 80)
    
    return image_processor, tokenizer


def get_model_memory_footprint(model: nn.Module) -> float:
    """Calculate model memory footprint in GB"""
    mem_params = sum([param.nelement() * param.element_size() for param in model.parameters()])
    mem_buffers = sum([buf.nelement() * buf.element_size() for buf in model.buffers()])
    mem_total = mem_params + mem_buffers
    return mem_total / 1024**3


if __name__ == "__main__":
    print("Testing MultimodalFakeNewsDetector...")
    
    # Create model
    model = MultimodalFakeNewsDetector()
    
    # Check memory
    mem_gb = get_model_memory_footprint(model)
    print(f"\nModel memory footprint: {mem_gb:.2f} GB")
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 2
    
    pixel_values = torch.randn(batch_size, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (batch_size, 50))
    attention_mask = torch.ones(batch_size, 50)
    
    with torch.no_grad():
        logits = model(pixel_values, input_ids, attention_mask)
    
    print(f"  Output logits shape: {logits.shape}")
    print(f"  Output sample: {logits[0]}")
    
    print("\n✓ Model test complete!")