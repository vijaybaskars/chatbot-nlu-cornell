"""
Simple Training Visualization Script
Generates loss and perplexity plots from training history
"""

import sys
from pathlib import Path

# FIX: Add project root to path so 'src' module can be found
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import matplotlib.pyplot as plt
import seaborn as sns
import glob

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

def load_checkpoint_history():
    """Load all checkpoints and extract metrics"""
    checkpoint_dir = Path('checkpoints')
    checkpoint_files = sorted(glob.glob(str(checkpoint_dir / 'checkpoint_epoch_*.pt')))
    
    if not checkpoint_files:
        print("❌ No checkpoints found!")
        return None
    
    history = {
        'epochs': [],
        'train_loss': [],
        'val_loss': [],
        'val_perplexity': []
    }
    
    for checkpoint_file in checkpoint_files:
        try:
            # Load with weights_only=False and src module available
            checkpoint = torch.load(checkpoint_file, map_location='cpu', weights_only=False)
            epoch = checkpoint.get('epoch', 0)
            train_loss = checkpoint.get('train_loss', 0)
            val_loss = checkpoint.get('val_loss', 0)
            val_ppl = checkpoint.get('val_perplexity', 0)
            
            history['epochs'].append(epoch)
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_perplexity'].append(val_ppl)
            
            print(f"  ✅ Loaded epoch {epoch}: Loss={val_loss:.4f}, PPL={val_ppl:.2f}")
            
        except Exception as e:
            print(f"  ⚠️  Skipping {Path(checkpoint_file).name}: {e}")
            continue
    
    return history

def plot_loss_curves(history):
    """Create loss curve plot"""
    plt.figure(figsize=(10, 6))
    
    plt.plot(history['epochs'], history['train_loss'], 
             marker='o', linewidth=2, label='Train Loss', color='#2E86AB')
    plt.plot(history['epochs'], history['val_loss'], 
             marker='s', linewidth=2, label='Validation Loss', color='#A23B72')
    
    # Mark best model
    best_epoch = history['epochs'][history['val_loss'].index(min(history['val_loss']))]
    best_val_loss = min(history['val_loss'])
    plt.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5, 
                label=f'Best Model (Epoch {best_epoch})')
    
    plt.xlabel('Epoch', fontsize=14, fontweight='bold')
    plt.ylabel('Loss', fontsize=14, fontweight='bold')
    plt.title('Training and Validation Loss', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = 'visualizations/training/loss_curves.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()

def plot_perplexity(history):
    """Create perplexity plot"""
    plt.figure(figsize=(10, 6))
    
    plt.plot(history['epochs'], history['val_perplexity'], 
             marker='o', linewidth=2, color='#F18F01', label='Validation Perplexity')
    
    # Mark best model
    best_epoch = history['epochs'][history['val_perplexity'].index(min(history['val_perplexity']))]
    best_ppl = min(history['val_perplexity'])
    plt.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5,
                label=f'Best: {best_ppl:.2f} at Epoch {best_epoch}')
    
    plt.xlabel('Epoch', fontsize=14, fontweight='bold')
    plt.ylabel('Perplexity', fontsize=14, fontweight='bold')
    plt.title('Validation Perplexity Over Training', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = 'visualizations/training/perplexity.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    plt.close()

def generate_summary_report(history):
    """Generate text summary"""
    best_val_idx = history['val_loss'].index(min(history['val_loss']))
    best_ppl_idx = history['val_perplexity'].index(min(history['val_perplexity']))
    
    improvement = ((history['train_loss'][0] - history['train_loss'][-1]) / history['train_loss'][0] * 100)
    
    report = f"""
Training Summary Report
=======================

Total Epochs: {len(history['epochs'])}

Training Loss:
  - Initial: {history['train_loss'][0]:.4f}
  - Final: {history['train_loss'][-1]:.4f}
  - Improvement: {improvement:.1f}%

Validation Loss:
  - Initial: {history['val_loss'][0]:.4f}
  - Final: {history['val_loss'][-1]:.4f}
  - Best: {min(history['val_loss']):.4f} at Epoch {history['epochs'][best_val_idx]}

Validation Perplexity:
  - Initial: {history['val_perplexity'][0]:.2f}
  - Final: {history['val_perplexity'][-1]:.2f}
  - Best: {min(history['val_perplexity']):.2f} at Epoch {history['epochs'][best_ppl_idx]}

Observations:
  - {'Overfitting detected (train-val gap > 0.5)' if history['train_loss'][-1] < history['val_loss'][-1] - 0.5 else 'Model generalizing well'}
  - Best model saved at epoch {history['epochs'][best_val_idx]}
"""
    
    output_path = 'visualizations/training/training_report.txt'
    with open(output_path, 'w') as f:
        f.write(report)
    
    print(f"✅ Saved: {output_path}")
    print(report)

def main():
    print("="*60)
    print("TRAINING VISUALIZATION")
    print("="*60)
    print()
    
    # Load history
    print("Loading checkpoint history...")
    history = load_checkpoint_history()
    
    if history is None or len(history['epochs']) == 0:
        print()
        print("❌ No training history found!")
        print()
        print("Available checkpoints:")
        import os
        if os.path.exists('checkpoints'):
            files = [f for f in os.listdir('checkpoints') if f.startswith('checkpoint_epoch_')]
            if files:
                for f in sorted(files):
                    print(f"  - {f}")
            else:
                print("  (none found)")
        return
    
    print(f"\n✅ Successfully loaded {len(history['epochs'])} epochs\n")
    
    # Generate plots
    print("Generating visualizations...")
    plot_loss_curves(history)
    plot_perplexity(history)
    print()
    
    # Generate report
    print("Generating summary report...")
    generate_summary_report(history)
    print()
    
    print("="*60)
    print("✅ VISUALIZATION COMPLETE!")
    print("="*60)
    print()
    print("Outputs:")
    print("  - visualizations/training/loss_curves.png")
    print("  - visualizations/training/perplexity.png")
    print("  - visualizations/training/training_report.txt")
    print()
    print("📊 Open the PNG files to see your training curves!")
    print("📝 Add these figures to your report.")

if __name__ == '__main__':
    main()
