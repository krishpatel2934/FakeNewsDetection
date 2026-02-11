"""
UPDATED: dataset_preparation.py with CLASS BALANCING
Handles class imbalance in Fakeddit dataset
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config_lightweight import Config


class FakedditPreprocessor:
    """Handles all dataset preparation tasks with class balancing"""
    
    def __init__(self, config: Config = Config):
        self.config = config
        self.dataset_cache_path = config.CACHE_DIR / "fakeddit_processed.pkl"
        self.split_cache_path = config.CACHE_DIR / "fakeddit_splits.json"
        self.raw_data_dir = config.DATA_DIR / "raw_fakeddit"
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_and_prepare(self, balance_strategy: str = 'oversample') -> Dict:
        """
        Process manually downloaded Fakeddit files with class balancing
        
        Args:
            balance_strategy: 'oversample', 'undersample', or 'none'
                - 'oversample': Oversample minority classes to match majority
                - 'undersample': Undersample majority class to match minority
                - 'none': Keep original distribution
        
        Returns: Dictionary with train/val/test splits
        """
        print("=" * 80)
        print("DATASET PREPARATION - FAKEDDIT (WITH CLASS BALANCING)")
        print("=" * 80)
        print(f"Balance Strategy: {balance_strategy}")
        
        # Check if already processed
        cache_suffix = f"_{balance_strategy}" if balance_strategy != 'none' else ""
        cache_path = self.config.CACHE_DIR / f"fakeddit_processed{cache_suffix}.pkl"
        split_path = self.config.CACHE_DIR / f"fakeddit_splits{cache_suffix}.json"
        
        if split_path.exists():
            print(f"\n✓ Loading cached splits from {split_path}")
            return self._load_splits(cache_path, split_path)
        
        # Check if raw files exist
        if not self._check_raw_files():
            self._print_download_instructions()
            raise FileNotFoundError("Fakeddit raw data files not found.")
        
        # Step 1: Load raw files
        print("\n[1/6] Loading raw TSV files...")
        raw_data = self._load_raw_files()
        
        # Step 2: Combine splits
        print("\n[2/6] Combining splits...")
        combined_df = self._combine_splits(raw_data)
        
        # Step 3: Create stratified subset
        print("\n[3/6] Creating stratified subset...")
        subset_df = self._create_stratified_subset(combined_df)
        
        # Step 4: Map labels (6-way to 3-way)
        print("\n[4/6] Mapping labels (6-way → 3-way)...")
        subset_df = self._map_labels(subset_df)
        
        # Step 5: Balance classes
        print(f"\n[5/6] Balancing classes ({balance_strategy})...")
        if balance_strategy == 'oversample':
            subset_df = self._oversample_minority_classes(subset_df)
        elif balance_strategy == 'undersample':
            subset_df = self._undersample_majority_class(subset_df)
        elif balance_strategy == 'none':
            print("   Skipping class balancing (using original distribution)")
        else:
            raise ValueError(f"Unknown balance strategy: {balance_strategy}")
        
        # Step 6: Split dataset
        print("\n[6/6] Splitting dataset (train/val/test)...")
        splits = self._split_dataset(subset_df)
        
        # Save processed data
        print("\nSaving processed data...")
        self._save_splits(splits, cache_path, split_path)
        
        print("\n✓ Dataset preparation complete!")
        self._print_split_statistics(splits)
        
        return splits
    
    def _oversample_minority_classes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Oversample minority classes to balance the dataset"""
        # Get class counts
        class_counts = df['label_3way'].value_counts()
        max_count = class_counts.max()
        
        print(f"\n   Original distribution:")
        for label_id, label_name in self.config.LABEL_NAMES.items():
            count = class_counts.get(label_id, 0)
            print(f"   {label_name}: {count:,}")
        
        print(f"\n   Target count per class: {max_count:,}")
        
        # Oversample each minority class
        balanced_dfs = []
        for label_id in self.config.LABEL_NAMES.keys():
            class_df = df[df['label_3way'] == label_id]
            current_count = len(class_df)
            
            if current_count < max_count:
                # Oversample by sampling with replacement
                n_samples_needed = max_count - current_count
                oversampled = class_df.sample(
                    n=n_samples_needed,
                    replace=True,
                    random_state=self.config.RANDOM_SEED
                )
                balanced_dfs.append(class_df)
                balanced_dfs.append(oversampled)
                print(f"   {self.config.LABEL_NAMES[label_id]}: Added {n_samples_needed:,} samples")
            else:
                balanced_dfs.append(class_df)
                print(f"   {self.config.LABEL_NAMES[label_id]}: No oversampling needed")
        
        # Combine and shuffle
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=self.config.RANDOM_SEED).reset_index(drop=True)
        
        print(f"\n   ✓ Balanced dataset size: {len(balanced_df):,}")
        
        # Print final distribution
        final_counts = balanced_df['label_3way'].value_counts()
        print(f"\n   Final distribution:")
        for label_id, label_name in self.config.LABEL_NAMES.items():
            count = final_counts.get(label_id, 0)
            pct = count / len(balanced_df) * 100
            print(f"   {label_name}: {count:,} ({pct:.1f}%)")
        
        return balanced_df
    
    def _undersample_majority_class(self, df: pd.DataFrame) -> pd.DataFrame:
        """Undersample majority class to balance the dataset"""
        # Get class counts
        class_counts = df['label_3way'].value_counts()
        min_count = class_counts.min()
        
        print(f"\n   Original distribution:")
        for label_id, label_name in self.config.LABEL_NAMES.items():
            count = class_counts.get(label_id, 0)
            print(f"   {label_name}: {count:,}")
        
        print(f"\n   Target count per class: {min_count:,}")
        
        # Undersample each class to min_count
        balanced_dfs = []
        for label_id in self.config.LABEL_NAMES.keys():
            class_df = df[df['label_3way'] == label_id]
            
            if len(class_df) > min_count:
                # Undersample
                undersampled = class_df.sample(
                    n=min_count,
                    random_state=self.config.RANDOM_SEED
                )
                balanced_dfs.append(undersampled)
                removed = len(class_df) - min_count
                print(f"   {self.config.LABEL_NAMES[label_id]}: Removed {removed:,} samples")
            else:
                balanced_dfs.append(class_df)
                print(f"   {self.config.LABEL_NAMES[label_id]}: No undersampling needed")
        
        # Combine and shuffle
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=self.config.RANDOM_SEED).reset_index(drop=True)
        
        print(f"\n   ✓ Balanced dataset size: {len(balanced_df):,}")
        
        # Print final distribution
        final_counts = balanced_df['label_3way'].value_counts()
        print(f"\n   Final distribution:")
        for label_id, label_name in self.config.LABEL_NAMES.items():
            count = final_counts.get(label_id, 0)
            pct = count / len(balanced_df) * 100
            print(f"   {label_name}: {count:,} ({pct:.1f}%)")
        
        return balanced_df
    
    def _check_raw_files(self) -> bool:
        """Check if raw TSV files exist"""
        required_files = [
            "all_train.tsv",
            "all_validate.tsv",
            "all_test_public.tsv"
        ]
        
        multimodal_files = [
            "multimodal_train.tsv",
            "multimodal_validate.tsv",
            "multimodal_test_public.tsv"
        ]
        
        all_exists = all((self.raw_data_dir / f).exists() for f in required_files)
        multimodal_exists = all((self.raw_data_dir / f).exists() for f in multimodal_files)
        
        return all_exists or multimodal_exists
    
    def _print_download_instructions(self):
        """Print download instructions"""
        print("\n" + "=" * 80)
        print("MANUAL DOWNLOAD REQUIRED")
        print("=" * 80)
        print("\nFakeddit dataset files not found!")
        print("\nPlease follow these steps:")
        print("\n1. Go to: https://drive.google.com/drive/folders/1jU7qgDqU1je9Y0PMKJ_f31yXRo5uWGFm")
        print("\n2. Download these files:")
        print("   - all_samples/all_train.tsv")
        print("   - all_samples/all_validate.tsv")
        print("   - all_samples/all_test_public.tsv")
        print("\n3. Place them in:")
        print(f"   {self.raw_data_dir.absolute()}")
        print("\n4. Run this script again")
        print("\n" + "=" * 80)
    
    def _load_raw_files(self) -> Dict[str, pd.DataFrame]:
        """Load raw TSV files"""
        raw_data = {}
        
        file_mapping = {
            'train': 'all_train.tsv',
            'val': 'all_validate.tsv',
            'test': 'all_test_public.tsv'
        }
        
        if not (self.raw_data_dir / file_mapping['train']).exists():
            file_mapping = {
                'train': 'multimodal_train.tsv',
                'val': 'multimodal_validate.tsv',
                'test': 'multimodal_test_public.tsv'
            }
        
        for split_name, filename in file_mapping.items():
            filepath = self.raw_data_dir / filename
            print(f"   Loading {filename}...")
            
            try:
                df = pd.read_csv(filepath, sep='\t')
                raw_data[split_name] = df
                print(f"   ✓ {split_name}: {len(df):,} samples")
            except Exception as e:
                print(f"   ✗ Error loading {filename}: {e}")
                raise
        
        return raw_data
    
    def _combine_splits(self, raw_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Combine all splits"""
        combined = pd.concat([
            raw_data['train'],
            raw_data['val'],
            raw_data['test']
        ], ignore_index=True)
        
        print(f"   Combined total: {len(combined):,} samples")
        return combined
    
    def _create_stratified_subset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create stratified subset"""
        label_col = '6_way_label' if '6_way_label' in df.columns else 'label'
        
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found")
        
        label_counts = df[label_col].value_counts()
        total_samples = len(df)
        
        print(f"   Total available: {total_samples:,}")
        print(f"   Target subset: {self.config.SUBSET_SIZE:,}")
        
        subset_dfs = []
        for label, count in label_counts.items():
            n_samples = int((count / total_samples) * self.config.SUBSET_SIZE)
            n_samples = min(n_samples, count)
            
            label_df = df[df[label_col] == label].sample(
                n=n_samples,
                random_state=self.config.RANDOM_SEED
            )
            subset_dfs.append(label_df)
            print(f"   Label {label}: {n_samples:,} samples")
        
        subset_df = pd.concat(subset_dfs, ignore_index=True)
        subset_df = subset_df.sample(frac=1, random_state=self.config.RANDOM_SEED).reset_index(drop=True)
        
        print(f"   ✓ Subset: {len(subset_df):,} samples")
        return subset_df
    
    def _map_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map 6-way to 3-way labels"""
        label_col = '6_way_label' if '6_way_label' in df.columns else 'label'
        df['label_3way'] = df[label_col].map(self.config.LABEL_MAPPING)
        
        assert df['label_3way'].isna().sum() == 0, "Unmapped labels found!"
        
        print("\n   Label distribution after mapping:")
        for label_id, label_name in self.config.LABEL_NAMES.items():
            count = (df['label_3way'] == label_id).sum()
            pct = count / len(df) * 100
            print(f"   {label_name} ({label_id}): {count:,} ({pct:.1f}%)")
        
        return df
    
    def _split_dataset(self, df: pd.DataFrame) -> Dict:
        """Split into train/val/test"""
        train_val_df, test_df = train_test_split(
            df,
            test_size=self.config.TEST_RATIO,
            stratify=df['label_3way'],
            random_state=self.config.RANDOM_SEED
        )
        
        val_ratio_adjusted = self.config.VAL_RATIO / (self.config.TRAIN_RATIO + self.config.VAL_RATIO)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio_adjusted,
            stratify=train_val_df['label_3way'],
            random_state=self.config.RANDOM_SEED
        )
        
        splits = {
            'train': self._df_to_dict(train_df),
            'val': self._df_to_dict(val_df),
            'test': self._df_to_dict(test_df)
        }
        
        return splits
    
    def _df_to_dict(self, df: pd.DataFrame) -> Dict:
        """Convert DataFrame to dict"""
        text_col = 'clean_title' if 'clean_title' in df.columns else 'title'
        
        if 'image_url' in df.columns:
            image_col = 'image_url'
        elif 'hasImage' in df.columns and 'id' in df.columns:
            df['constructed_image_url'] = df.apply(
                lambda row: f"https://i.redd.it/{row['id']}.jpg" if row.get('hasImage', False) else "",
                axis=1
            )
            image_col = 'constructed_image_url'
        else:
            image_col = None
        
        id_col = 'id' if 'id' in df.columns else None
        
        return {
            'id': df[id_col].tolist() if id_col else list(range(len(df))),
            'text': df[text_col].fillna("").tolist(),
            'image_url': df[image_col].fillna("").tolist() if image_col else [""] * len(df),
            'label': df['label_3way'].tolist()
        }
    
    def _save_splits(self, splits: Dict, cache_path: Path, split_path: Path):
        """Save splits"""
        save_data = {
            'train': {'size': len(splits['train']['id']), 'ids': splits['train']['id'][:100]},
            'val': {'size': len(splits['val']['id']), 'ids': splits['val']['id'][:100]},
            'test': {'size': len(splits['test']['id']), 'ids': splits['test']['id'][:100]}
        }
        
        with open(split_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        with open(cache_path, 'wb') as f:
            pickle.dump(splits, f)
        
        print(f"   ✓ Saved to {split_path}")
    
    def _load_splits(self, cache_path: Path, split_path: Path) -> Dict:
        """Load splits"""
        with open(cache_path, 'rb') as f:
            splits = pickle.load(f)
        
        self._print_split_statistics(splits)
        return splits
    
    def _print_split_statistics(self, splits: Dict):
        """Print split statistics"""
        print("\n" + "=" * 80)
        print("SPLIT STATISTICS")
        print("=" * 80)
        
        for split_name in ['train', 'val', 'test']:
            data = splits[split_name]
            labels = data['label']
            
            print(f"\n{split_name.upper()}:")
            print(f"  Total samples: {len(labels):,}")
            
            for label_id, label_name in self.config.LABEL_NAMES.items():
                count = labels.count(label_id)
                pct = count / len(labels) * 100
                print(f"  {label_name}: {count:,} ({pct:.1f}%)")
        
        print("=" * 80)


def prepare_dataset(balance_strategy: str = 'oversample'):
    """
    Main function to prepare dataset
    
    Args:
        balance_strategy: 'oversample', 'undersample', or 'none'
    """
    preprocessor = FakedditPreprocessor()
    splits = preprocessor.download_and_prepare(balance_strategy=balance_strategy)
    return splits


if __name__ == "__main__":
    import sys
    
    # Allow command-line argument for balance strategy
    strategy = sys.argv[1] if len(sys.argv) > 1 else 'oversample'
    
    print(f"\nUsing balance strategy: {strategy}")
    print("Options: 'oversample', 'undersample', 'none'\n")
    
    splits = prepare_dataset(balance_strategy=strategy)
    print("\n✓ Dataset preparation complete!")