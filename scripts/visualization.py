"""
Visualization utilities for training analysis.

This module provides visualization tools for:
- Training curves (loss, perplexity, BLEU over epochs)
- Attention heatmaps
- Learning rate schedule
- Metric comparisons

Usage:
    from src.training.visualization import TrainingVisualizer
    
    viz = TrainingVisualizer()
    viz.plot_training_curves(metric_tracker)
    viz.plot_attention_heatmap(model, src, trg, vocab)
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import torch

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class TrainingVisualizer:
    """
    Visualization utilities for training analysis.
    
    Features:
    - Training curve plots
    - Attention heatmap visualization
    - Learning rate schedule plot
    - Metric comparison plots
    
    Example:
        >>> viz = TrainingVisualizer(save_dir='plots')
        >>> viz.plot_training_curves(metric_tracker)
        >>> viz.plot_lr_schedule(lr_scheduler)
    """
    
    def __init__(self, save_dir: str = 'plots'):
        """
        Initialize visualizer.
        
        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_training_curves(
        self,
        metric_tracker,
        metrics: Optional[List[str]] = None,
        save_name: str = 'training_curves.png'
    ):
        """
        Plot training and validation curves.
        
        Args:
            metric_tracker: MetricTracker from callbacks
            metrics: List of metrics to plot (default: loss and perplexity)
            save_name: Filename to save plot
        
        Example:
            >>> viz.plot_training_curves(
            ...     metric_tracker,
            ...     metrics=['train_loss', 'val_loss', 'train_perplexity', 'val_perplexity']
            ... )
        """
        if metrics is None:
            metrics = ['train_loss', 'val_loss']
        
        # Filter available metrics
        available_metrics = [m for m in metrics if m in metric_tracker.history]
        
        if not available_metrics:
            print("No metrics available to plot")
            return
        
        # Create subplots
        n_metrics = len(available_metrics)
        fig, axes = plt.subplots(1, min(n_metrics, 2), figsize=(14, 5))
        
        if n_metrics == 1:
            axes = [axes]
        
        # Plot each metric
        for idx, metric in enumerate(available_metrics[:2]):
            ax = axes[idx] if idx < len(axes) else axes[-1]
            
            history = metric_tracker.get_history(metric)
            epochs = list(range(1, len(history) + 1))
            
            ax.plot(epochs, history, marker='o', linewidth=2, markersize=4)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
            ax.set_title(f'{metric.replace("_", " ").title()} Over Epochs', fontsize=14)
            ax.grid(True, alpha=0.3)
            
            # Mark best value
            if 'loss' in metric.lower():
                best_val, best_epoch = metric_tracker.get_best(metric, mode='min')
                ax.axhline(y=best_val, color='r', linestyle='--', alpha=0.5, label=f'Best: {best_val:.4f}')
                ax.axvline(x=best_epoch+1, color='r', linestyle='--', alpha=0.5)
            
            ax.legend()
        
        plt.tight_layout()
        save_path = self.save_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training curves saved to {save_path}")
        plt.close()
    
    def plot_lr_schedule(
        self,
        lr_scheduler,
        save_name: str = 'lr_schedule.png'
    ):
        """
        Plot learning rate schedule over epochs.
        
        Args:
            lr_scheduler: LRScheduler from callbacks
            save_name: Filename to save plot
        
        Example:
            >>> viz.plot_lr_schedule(lr_scheduler)
        """
        history = lr_scheduler.lr_history
        epochs = list(range(len(history)))
        
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, history, marker='o', linewidth=2, markersize=4)
        plt.xlabel('Step', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.title('Learning Rate Schedule', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        # Annotate reductions
        for i in range(1, len(history)):
            if history[i] < history[i-1]:
                plt.axvline(x=i, color='r', linestyle='--', alpha=0.3)
                plt.annotate(
                    f'↓ {history[i]:.2e}',
                    xy=(i, history[i]),
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=9
                )
        
        plt.tight_layout()
        save_path = self.save_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ LR schedule saved to {save_path}")
        plt.close()
    
    def plot_attention_heatmap(
        self,
        model,
        src_tokens: List[str],
        trg_tokens: List[str],
        attention_weights: torch.Tensor,
        save_name: str = 'attention_heatmap.png'
    ):
        """
        Plot attention heatmap.
        
        Args:
            model: Seq2Seq model
            src_tokens: Source sequence tokens
            trg_tokens: Target sequence tokens
            attention_weights: Attention weights [trg_len, src_len]
            save_name: Filename to save plot
        
        Example:
            >>> # Get attention weights from model
            >>> outputs, attention_weights = model(src, src_lengths, trg)
            >>> attention = attention_weights[0].cpu().numpy()  # First in batch
            >>> 
            >>> viz.plot_attention_heatmap(
            ...     model,
            ...     src_tokens=['hello', 'world'],
            ...     trg_tokens=['bonjour', 'monde'],
            ...     attention_weights=attention
            ... )
        """
        # Convert to numpy if tensor
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.cpu().detach().numpy()
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            attention_weights,
            xticklabels=src_tokens,
            yticklabels=trg_tokens,
            cmap='YlOrRd',
            cbar_kws={'label': 'Attention Weight'},
            square=False
        )
        
        plt.xlabel('Source Tokens', fontsize=12)
        plt.ylabel('Target Tokens', fontsize=12)
        plt.title('Attention Heatmap', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        save_path = self.save_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Attention heatmap saved to {save_path}")
        plt.close()
    
    def plot_metric_comparison(
        self,
        metrics_dict: Dict[str, List[float]],
        title: str = 'Metric Comparison',
        save_name: str = 'metric_comparison.png'
    ):
        """
        Plot comparison of multiple metrics.
        
        Args:
            metrics_dict: Dictionary of metric_name -> values
            title: Plot title
            save_name: Filename to save plot
        
        Example:
            >>> viz.plot_metric_comparison({
            ...     'BLEU-1': [0.3, 0.35, 0.4, 0.42],
            ...     'BLEU-2': [0.2, 0.25, 0.3, 0.32],
            ...     'BLEU-4': [0.1, 0.15, 0.2, 0.22]
            ... })
        """
        plt.figure(figsize=(10, 6))
        
        for metric_name, values in metrics_dict.items():
            epochs = list(range(1, len(values) + 1))
            plt.plot(epochs, values, marker='o', label=metric_name, linewidth=2)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title(title, fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.save_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Metric comparison saved to {save_path}")
        plt.close()


def plot_all_training_results(
    metric_tracker,
    lr_scheduler,
    save_dir: str = 'plots'
):
    """
    Generate all training visualization plots.
    
    Args:
        metric_tracker: MetricTracker from training
        lr_scheduler: LRScheduler from training
        save_dir: Directory to save plots
    
    Example:
        >>> # After training
        >>> plot_all_training_results(metric_tracker, lr_scheduler)
    """
    viz = TrainingVisualizer(save_dir=save_dir)
    
    print("\n📊 Generating training visualizations...")
    
    # Plot training curves
    viz.plot_training_curves(
        metric_tracker,
        metrics=['train_loss', 'val_loss'],
        save_name='loss_curves.png'
    )
    
    # Plot perplexity if available
    if 'train_perplexity' in metric_tracker.history:
        viz.plot_training_curves(
            metric_tracker,
            metrics=['train_perplexity', 'val_perplexity'],
            save_name='perplexity_curves.png'
        )
    
    # Plot LR schedule
    viz.plot_lr_schedule(lr_scheduler, save_name='lr_schedule.png')
    
    print("✅ All visualizations generated!")


if __name__ == '__main__':
    # Example usage
    print("Visualization utilities loaded")
    print("Use TrainingVisualizer class to create plots")
