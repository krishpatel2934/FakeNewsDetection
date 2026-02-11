"""
Checkpoint Converter
Converts old PEFT checkpoint format to new format

This fixes the .base_layer.weight → .weight mismatch
"""
import torch
from pathlib import Path
import shutil
from datetime import datetime


def convert_checkpoint(checkpoint_dir: Path, output_dir: Path = None):
    """
    Convert old PEFT checkpoint to new format
    
    Args:
        checkpoint_dir: Path to checkpoint directory (e.g., checkpoints/best)
        output_dir: Output directory (default: checkpoint_dir with _converted suffix)
    """
    
    checkpoint_dir = Path(checkpoint_dir)
    
    if output_dir is None:
        output_dir = checkpoint_dir.parent / f"{checkpoint_dir.name}_converted"
    else:
        output_dir = Path(output_dir)
    
    print("=" * 80)
    print("PEFT CHECKPOINT CONVERTER")
    print("=" * 80)
    print(f"\nInput: {checkpoint_dir}")
    print(f"Output: {output_dir}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy all files first
    print("\nCopying checkpoint files...")
    for item in checkpoint_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, output_dir / item.name)
            print(f"  ✓ Copied: {item.name}")
    
    # Find and convert adapter model files
    adapter_files = list(checkpoint_dir.glob("**/adapter_model.bin")) + \
                   list(checkpoint_dir.glob("**/pytorch_model.bin"))
    
    if not adapter_files:
        print("\n⚠ Warning: No adapter_model.bin or pytorch_model.bin found")
        print("Checking for safetensors...")
        adapter_files = list(checkpoint_dir.glob("**/adapter_model.safetensors"))
    
    print(f"\nFound {len(adapter_files)} model files to convert")
    
    for model_file in adapter_files:
        print(f"\nProcessing: {model_file.name}")
        
        # Load state dict
        if model_file.suffix == '.bin':
            state_dict = torch.load(model_file, map_location='cpu')
        else:
            from safetensors.torch import load_file
            state_dict = load_file(model_file)
        
        # Convert keys
        new_state_dict = {}
        converted_count = 0
        
        for key, value in state_dict.items():
            # Check if key has .base_layer. in it
            if '.base_layer.' in key:
                # Remove .base_layer.
                new_key = key.replace('.base_layer.', '.')
                new_state_dict[new_key] = value
                converted_count += 1
                print(f"    Converted: {key} → {new_key}")
            else:
                # Keep as is
                new_state_dict[key] = value
        
        print(f"  ✓ Converted {converted_count} keys")
        
        # Save converted model
        output_file = output_dir / model_file.name
        
        if model_file.suffix == '.bin':
            torch.save(new_state_dict, output_file)
        else:
            from safetensors.torch import save_file
            save_file(new_state_dict, output_file)
        
        print(f"  ✓ Saved: {output_file}")
    
    # Create backup info
    backup_info = output_dir / 'conversion_info.txt'
    with open(backup_info, 'w') as f:
        f.write(f"Converted from: {checkpoint_dir}\n")
        f.write(f"Conversion date: {datetime.now()}\n")
        f.write(f"Converted keys: {converted_count}\n")
        f.write(f"\nOriginal PEFT format: .base_layer.weight\n")
        f.write(f"New PEFT format: .weight\n")
    
    print("\n" + "=" * 80)
    print("CONVERSION COMPLETE")
    print("=" * 80)
    print(f"\nConverted checkpoint saved to: {output_dir}")
    print(f"\nTo use the converted checkpoint:")
    print(f"  1. Rename: checkpoints/best → checkpoints/best_old")
    print(f"  2. Rename: {output_dir} → checkpoints/best")
    print(f"  3. Run your explainer scripts")
    print("=" * 80)
    
    return output_dir


def convert_all_checkpoints():
    """Convert all checkpoints in checkpoints directory"""
    checkpoints_dir = Path("checkpoints")
    
    if not checkpoints_dir.exists():
        print(f"Error: {checkpoints_dir} not found")
        return
    
    print("=" * 80)
    print("CONVERTING ALL CHECKPOINTS")
    print("=" * 80)
    
    # Find all checkpoint subdirectories
    checkpoint_dirs = [d for d in checkpoints_dir.iterdir() if d.is_dir()]
    
    print(f"\nFound {len(checkpoint_dirs)} checkpoint directories:")
    for d in checkpoint_dirs:
        print(f"  - {d.name}")
    
    print("\nConverting...")
    
    for checkpoint_dir in checkpoint_dirs:
        print(f"\n{'='*80}")
        print(f"Converting: {checkpoint_dir.name}")
        print(f"{'='*80}")
        
        try:
            convert_checkpoint(checkpoint_dir)
        except Exception as e:
            print(f"⚠ Error converting {checkpoint_dir.name}: {e}")
            continue
    
    print("\n" + "=" * 80)
    print("ALL CONVERSIONS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Convert specific checkpoint
        checkpoint_path = sys.argv[1]
        convert_checkpoint(Path(checkpoint_path))
    else:
        # Convert all checkpoints
        print("Converting all checkpoints in checkpoints/ directory...")
        print("To convert a specific checkpoint, run:")
        print("  python convert_checkpoint.py checkpoints/best")
        print()
        
        response = input("Convert all checkpoints? (y/n): ")
        if response.lower() == 'y':
            convert_all_checkpoints()
        else:
            print("\nTo convert a specific checkpoint:")
            print("  python convert_checkpoint.py checkpoints/best")