"""
Trainer for Lightweight Multimodal Model
Simple classification with CrossEntropyLoss
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

from config_lightweight import Config


class LightweightTrainer:
    """Trainer for lightweight model"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Config = Config,
        device: str = 'cuda'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Move model to device
        self.model = self.model.to(device)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup scheduler
        self.scheduler = self._create_scheduler()
        
        # Setup gradient scaler
        self.use_amp = (config.USE_FP16 or config.USE_BF16) and device == 'cuda'
        self.dtype = torch.bfloat16 if config.USE_BF16 else (torch.float16 if config.USE_FP16 else torch.float32)
        
        if config.USE_FP16:
            self.scaler = GradScaler(enabled=True)
        else:
            self.scaler = None
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        
        # History
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1_macro': [],
        }
        
        print("\n" + "=" * 80)
        print("LIGHTWEIGHT TRAINER INITIALIZED")
        print("=" * 80)
        print(f"  Device: {device}")
        print(f"  Dtype: {self.dtype}")
        print(f"  Learning rate: {config.LEARNING_RATE}")
        print(f"  Epochs: {config.NUM_EPOCHS}")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches: {len(val_loader)}")
        print("=" * 80)
    
    def _create_optimizer(self):
        """Create optimizer"""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        optimizer = AdamW(
            trainable_params,
            lr=self.config.LEARNING_RATE,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        return optimizer
    
    def _create_scheduler(self):
        """Create scheduler"""
        num_training_steps = len(self.train_loader) * self.config.NUM_EPOCHS // self.config.GRADIENT_ACCUMULATION_STEPS
        num_warmup_steps = int(num_training_steps * self.config.WARMUP_RATIO)
        
        scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
        return scheduler
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}/{self.config.NUM_EPOCHS}",
            leave=True
        )
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            if self.use_amp:
                with autocast(dtype=self.dtype):
                    logits = self.model(pixel_values, input_ids, attention_mask)
                    loss = self.criterion(logits, labels)
                    loss = loss / self.config.GRADIENT_ACCUMULATION_STEPS
            else:
                logits = self.model(pixel_values, input_ids, attention_mask)
                loss = self.criterion(logits, labels)
                loss = loss / self.config.GRADIENT_ACCUMULATION_STEPS
            
            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient accumulation
            if (step + 1) % self.config.GRADIENT_ACCUMULATION_STEPS == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.MAX_GRAD_NORM
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.MAX_GRAD_NORM
                    )
                    self.optimizer.step()
                
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
            
            # Calculate accuracy
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            # Update metrics
            total_loss += loss.item() * self.config.GRADIENT_ACCUMULATION_STEPS
            
            # Update progress bar
            current_acc = 100 * correct / total
            progress_bar.set_postfix({
                'loss': f'{loss.item() * self.config.GRADIENT_ACCUMULATION_STEPS:.4f}',
                'acc': f'{current_acc:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        progress_bar = tqdm(
            self.val_loader,
            desc="Validating",
            leave=False
        )
        
        for batch in progress_bar:
            pixel_values = batch['pixel_values'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            if self.use_amp:
                with autocast(dtype=self.dtype):
                    logits = self.model(pixel_values, input_ids, attention_mask)
                    loss = self.criterion(logits, labels)
            else:
                logits = self.model(pixel_values, input_ids, attention_mask)
                loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            
            # Get predictions
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        
        # Calculate metrics
        metrics = self._calculate_metrics(all_preds, all_labels)
        metrics['loss'] = avg_loss
        
        return avg_loss, metrics
    
    def _calculate_metrics(self, preds, labels):
        """Calculate metrics"""
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
        
        preds = np.array(preds)
        labels = np.array(labels)
        
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
            'f1_weighted': f1_score(labels, preds, average='weighted', zero_division=0),
            'precision': precision_score(labels, preds, average='macro', zero_division=0),
            'recall': recall_score(labels, preds, average='macro', zero_division=0),
        }
        
        # Per-class metrics
        cm = confusion_matrix(labels, preds)
        for i, name in self.config.LABEL_NAMES.items():
            if i < len(cm):
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                
                metrics[f'{name}_precision'] = prec
                metrics[f'{name}_recall'] = rec
                metrics[f'{name}_f1'] = f1
        
        return metrics
    
    def train(self):
        """Main training loop"""
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        
        for epoch in range(self.config.NUM_EPOCHS):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1_macro'].append(val_metrics['f1_macro'])
            
            # Print metrics
            print(f"\n{'='*80}")
            print(f"Epoch {epoch + 1}/{self.config.NUM_EPOCHS}")
            print(f"{'='*80}")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']*100:.2f}%")
            print(f"  Val F1 (Macro): {val_metrics['f1_macro']:.4f}")
            
            # Per-class F1
            print(f"\n  Per-Class F1:")
            for name in self.config.LABEL_NAMES.values():
                if f'{name}_f1' in val_metrics:
                    print(f"    {name}: {val_metrics[f'{name}_f1']:.4f}")
            
            print(f"{'='*80}")
            
            # Save best model
            if val_metrics['f1_macro'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1_macro']
                self.best_epoch = epoch
                self.save_checkpoint('best')
                print(f"  ✓ New best model! F1: {self.best_val_f1:.4f}")
            
            # Save checkpoint
            self.save_checkpoint(f'epoch_{epoch + 1}')
            
            # Early stopping
            if epoch - self.best_epoch >= self.config.EARLY_STOPPING_PATIENCE:
                print(f"\n⚠ Early stopping at epoch {epoch + 1}")
                break
        
        print("\n" + "=" * 80)
        print("TRAINING COMPLETE")
        print("=" * 80)
        print(f"  Best epoch: {self.best_epoch + 1}")
        print(f"  Best F1: {self.best_val_f1:.4f}")
        print("=" * 80)
        
        self.save_history()
    
    def save_checkpoint(self, name: str):
        """Save checkpoint"""
        save_path = self.config.CHECKPOINTS_DIR / name
        save_path.mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(str(save_path))
        
        state = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_val_f1': self.best_val_f1,
        }
        torch.save(state, save_path / 'training_state.pt')
    
    def save_history(self):
        """Save history"""
        history_path = self.config.RESULTS_DIR / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)