"""
Training callbacks for intelligent training management.

This module provides reusable callbacks for:
- Early stopping when validation metric plateaus
- Learning rate scheduling (ReduceLROnPlateau)
- Best model checkpoint saving
- Metric tracking and history

SAFETY: These callbacks work with standard PyTorch models and optimizers.
No model architecture modifications required.

Example:
    >>> from src.training.callbacks import create_training_callbacks
    >>> 
    >>> early_stop, lr_scheduler, best_saver, tracker = create_training_callbacks(
    ...     optimizer=optimizer,
    ...     save_dir='checkpoints',
    ...     early_stopping_patience=5,
    ...     lr_scheduler_patience=2,
    ...     mode='min'
    ... )
    >>> 
    >>> for epoch in range(num_epochs):
    ...     val_loss = train_and_validate()
    ...     
    ...     # Update callbacks
    ...     tracker.update({'val_loss': val_loss})
    ...     lr_scheduler.step(val_loss)
    ...     best_saver.step(val_loss, model, optimizer, epoch)
    ...     
    ...     if early_stop.step(val_loss, model):
    ...         print("Early stopping!")
    ...         break
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Dict, List, Any, Tuple
from pathlib import Path
import logging
import copy

logger = logging.getLogger(__name__)


class Callback:
    """
    Base class for training callbacks.
    
    Provides common interface for all callbacks:
    - on_epoch_end: Called after each epoch
    - on_train_end: Called when training finishes
    - get_state: Get callback state for checkpointing
    - load_state: Load callback state from checkpoint
    """
    
    def on_epoch_end(self, epoch: int, metrics: Dict[str, float]) -> bool:
        """
        Called at the end of each epoch.
        
        Args:
            epoch: Current epoch number
            metrics: Dictionary of metric values
        
        Returns:
            bool: True if training should stop, False to continue
        """
        return False
    
    def on_train_end(self) -> None:
        """Called when training ends."""
        pass
    
    def get_state(self) -> Dict[str, Any]:
        """Get callback state for checkpointing."""
        return {}
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """Load callback state from checkpoint."""
        pass


class EarlyStopping(Callback):
    """
    Early stopping callback - stops training when metric plateaus.
    
    Monitors a validation metric and stops training if it doesn't improve
    for `patience` epochs. Optionally restores best model weights.
    
    Features:
    - Configurable patience (epochs to wait)
    - Minimum delta (improvement threshold)
    - Mode: 'min' for loss, 'max' for accuracy/BLEU
    - Optional best weights restoration
    
    Example:
        >>> early_stop = EarlyStopping(patience=5, delta=0.001, mode='min')
        >>> 
        >>> for epoch in range(100):
        ...     val_loss = validate_model()
        ...     
        ...     if early_stop.step(val_loss, model):
        ...         print(f"Early stopping at epoch {epoch}")
        ...         break
        ...     
        ...     print(f"Best: {early_stop.best_value:.4f}, "
        ...           f"Wait: {early_stop.wait_count}/{early_stop.patience}")
    
    Attributes:
        patience: Number of epochs to wait without improvement
        delta: Minimum improvement threshold
        mode: 'min' for metrics to minimize, 'max' for metrics to maximize
        best_value: Best metric value seen so far
        wait_count: Epochs waited since last improvement
        stopped_epoch: Epoch where training stopped (if stopped)
    """
    
    def __init__(
        self,
        patience: int = 5,
        delta: float = 0.0,
        mode: str = 'min',
        restore_best_weights: bool = False,
        verbose: bool = True
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait without improvement
            delta: Minimum improvement threshold (e.g., 0.001)
            mode: 'min' for loss (lower is better), 'max' for accuracy
            restore_best_weights: Whether to restore best model weights when stopping
            verbose: Whether to print messages
        
        Raises:
            ValueError: If mode is not 'min' or 'max'
        """
        if mode not in ['min', 'max']:
            raise ValueError(f"Mode must be 'min' or 'max', got '{mode}'")
        
        super().__init__()
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        
        # State
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.wait_count = 0
        self.stopped_epoch = 0
        self.best_weights = None
        
        # For comparison
        if mode == 'min':
            self.monitor_op = lambda current, best: current < (best - delta)
        else:
            self.monitor_op = lambda current, best: current > (best + delta)
    
    def step(self, current_value: float, model: Optional[nn.Module] = None) -> bool:
        """
        Update early stopping state.
        
        Args:
            current_value: Current metric value to monitor
            model: Model to save best weights (required if restore_best_weights=True)
        
        Returns:
            bool: True if training should stop, False to continue
        
        Example:
            >>> early_stop = EarlyStopping(patience=3, mode='min')
            >>> early_stop.step(5.0)  # First epoch, becomes best
            False
            >>> early_stop.step(4.8)  # Improved
            False
            >>> early_stop.step(4.9)  # No improvement, wait_count=1
            False
            >>> early_stop.step(5.1)  # No improvement, wait_count=2
            False
            >>> early_stop.step(5.2)  # No improvement, wait_count=3, STOP!
            True
        """
        # Check if current value is better than best
        if self.monitor_op(current_value, self.best_value):
            # Improvement!
            if self.verbose:
                logger.info(
                    f"Metric improved from {self.best_value:.6f} to {current_value:.6f}"
                )
            
            self.best_value = current_value
            self.wait_count = 0
            
            # Save best weights if requested
            if self.restore_best_weights and model is not None:
                self.best_weights = copy.deepcopy(model.state_dict())
        
        else:
            # No improvement
            self.wait_count += 1
            
            if self.verbose:
                logger.info(
                    f"No improvement for {self.wait_count} epochs "
                    f"(patience: {self.patience})"
                )
            
            # Check if should stop
            if self.wait_count >= self.patience:
                if self.verbose:
                    logger.info(f"Early stopping triggered after {self.wait_count} epochs")
                
                # Restore best weights if requested
                if self.restore_best_weights and model is not None and self.best_weights is not None:
                    if self.verbose:
                        logger.info("Restoring best model weights")
                    model.load_state_dict(self.best_weights)
                
                return True
        
        return False
    
    def get_state(self) -> Dict[str, Any]:
        """Get state for checkpointing."""
        return {
            'best_value': self.best_value,
            'wait_count': self.wait_count,
            'stopped_epoch': self.stopped_epoch,
            'best_weights': self.best_weights
        }
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        self.best_value = state.get('best_value', self.best_value)
        self.wait_count = state.get('wait_count', 0)
        self.stopped_epoch = state.get('stopped_epoch', 0)
        self.best_weights = state.get('best_weights', None)


class LRScheduler(Callback):
    """
    Learning rate scheduler wrapper - reduces LR when metric plateaus.
    
    Wraps PyTorch's ReduceLROnPlateau scheduler with:
    - Learning rate history tracking
    - Easy integration with training loop
    - State management for checkpointing
    
    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> lr_scheduler = LRScheduler(
        ...     optimizer,
        ...     mode='min',
        ...     factor=0.5,
        ...     patience=2
        ... )
        >>> 
        >>> for epoch in range(100):
        ...     val_loss = validate()
        ...     lr_scheduler.step(val_loss)
        ...     
        ...     print(f"Current LR: {lr_scheduler.get_last_lr():.6f}")
    
    Attributes:
        optimizer: PyTorch optimizer
        scheduler: ReduceLROnPlateau scheduler
        lr_history: List of learning rates over time
    """
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        mode: str = 'min',
        factor: float = 0.5,
        patience: int = 2,
        threshold: float = 0.0001,
        threshold_mode: str = 'rel',
        cooldown: int = 0,
        min_lr: float = 1e-8,
        verbose: bool = True
    ):
        """
        Initialize LR scheduler.
        
        Args:
            optimizer: PyTorch optimizer to adjust
            mode: 'min' for loss, 'max' for accuracy
            factor: Factor to reduce LR (new_lr = lr * factor)
            patience: Epochs to wait before reducing LR
            threshold: Minimum improvement threshold
            threshold_mode: 'rel' or 'abs'
            cooldown: Epochs to wait after LR reduction
            min_lr: Minimum learning rate
            verbose: Whether to print LR changes
        
        Example:
            >>> # Reduce LR by half if loss doesn't improve for 2 epochs
            >>> scheduler = LRScheduler(optimizer, factor=0.5, patience=2)
        """
        super().__init__()
        self.optimizer = optimizer
        self.verbose = verbose
        
        # Create PyTorch scheduler (without verbose - not supported in all PyTorch versions)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            threshold=threshold,
            threshold_mode=threshold_mode,
            cooldown=cooldown,
            min_lr=min_lr
        )
        
        # Track LR history
        self.lr_history: List[float] = []
        self._record_lr()
    
    def step(self, metric: float) -> None:
        """
        Update learning rate based on metric.
        
        Args:
            metric: Current metric value (loss or accuracy)
        
        Example:
            >>> scheduler = LRScheduler(optimizer)
            >>> val_loss = 3.5
            >>> scheduler.step(val_loss)
        """
        old_lr = self.get_last_lr()
        self.scheduler.step(metric)
        new_lr = self.get_last_lr()
        
        # Record LR
        self._record_lr()
        
        # Log if LR changed
        if new_lr != old_lr and self.verbose:
            logger.info(f"Learning rate reduced: {old_lr:.2e} → {new_lr:.2e}")
    
    def get_last_lr(self) -> float:
        """
        Get current learning rate.
        
        Returns:
            float: Current learning rate
        
        Example:
            >>> scheduler = LRScheduler(optimizer)
            >>> print(f"Current LR: {scheduler.get_last_lr():.6f}")
            Current LR: 0.001000
        """
        return self.optimizer.param_groups[0]['lr']
    
    def _record_lr(self) -> None:
        """Record current LR to history."""
        self.lr_history.append(self.get_last_lr())
    
    def get_state(self) -> Dict[str, Any]:
        """Get state for checkpointing."""
        return {
            'scheduler_state': self.scheduler.state_dict(),
            'lr_history': self.lr_history
        }
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        if 'scheduler_state' in state:
            self.scheduler.load_state_dict(state['scheduler_state'])
        if 'lr_history' in state:
            self.lr_history = state['lr_history']


class BestModelSaver(Callback):
    """
    Saves best model checkpoint when metric improves.
    
    Features:
    - Tracks best metric value
    - Saves checkpoint automatically when improved
    - Configurable save path
    - Optional: Keep top-k checkpoints
    
    Example:
        >>> saver = BestModelSaver(
        ...     save_dir='checkpoints',
        ...     mode='min',
        ...     prefix='best'
        ... )
        >>> 
        >>> for epoch in range(100):
        ...     val_loss = validate()
        ...     
        ...     # Save if improved
        ...     saver.step(
        ...         metric=val_loss,
        ...         model=model,
        ...         optimizer=optimizer,
        ...         epoch=epoch
        ...     )
        >>> 
        >>> print(f"Best model saved at: {saver.best_path}")
    
    Attributes:
        save_dir: Directory to save checkpoints
        mode: 'min' or 'max'
        best_value: Best metric value seen
        best_path: Path to best checkpoint
        best_epoch: Epoch of best checkpoint
    """
    
    def __init__(
        self,
        save_dir: str = 'checkpoints',
        mode: str = 'min',
        prefix: str = 'best',
        save_optimizer: bool = True,
        verbose: bool = True
    ):
        """
        Initialize best model saver.
        
        Args:
            save_dir: Directory to save checkpoints
            mode: 'min' for loss, 'max' for accuracy
            prefix: Prefix for checkpoint filename
            save_optimizer: Whether to save optimizer state
            verbose: Whether to print messages
        
        Example:
            >>> saver = BestModelSaver('checkpoints', mode='min')
        """
        if mode not in ['min', 'max']:
            raise ValueError(f"Mode must be 'min' or 'max', got '{mode}'")
        
        super().__init__()
        self.save_dir = Path(save_dir)
        self.mode = mode
        self.prefix = prefix
        self.save_optimizer = save_optimizer
        self.verbose = verbose
        
        # Create save directory
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # State
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_path: Optional[Path] = None
        self.best_epoch = 0
        
        # Comparison function
        if mode == 'min':
            self.is_better = lambda current, best: current < best
        else:
            self.is_better = lambda current, best: current > best
    
    def step(
        self,
        metric: float,
        model: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        epoch: int = 0,
        **extra_state
    ) -> bool:
        """
        Save checkpoint if metric improved.
        
        Args:
            metric: Current metric value
            model: Model to save
            optimizer: Optimizer to save (optional)
            epoch: Current epoch number
            **extra_state: Additional state to save (e.g., {'bleu': 0.25})
        
        Returns:
            bool: True if checkpoint was saved, False otherwise
        
        Example:
            >>> saver = BestModelSaver('checkpoints')
            >>> saved = saver.step(
            ...     metric=3.5,
            ...     model=model,
            ...     optimizer=optimizer,
            ...     epoch=10,
            ...     bleu=0.25,
            ...     train_loss=4.2
            ... )
            >>> if saved:
            ...     print(f"New best model saved at epoch {epoch}")
        """
        # Check if improved
        if self.is_better(metric, self.best_value):
            # Update best
            old_best = self.best_value
            self.best_value = metric
            self.best_epoch = epoch
            
            # Create checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metric_value': metric,
                'metric_mode': self.mode
            }
            
            # Add optimizer if requested
            if self.save_optimizer and optimizer is not None:
                checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            
            # Add extra state
            checkpoint.update(extra_state)
            
            # Save checkpoint
            self.best_path = self.save_dir / f'{self.prefix}_model.pt'
            torch.save(checkpoint, self.best_path)
            
            if self.verbose:
                logger.info(
                    f"Best model saved at epoch {epoch}: "
                    f"metric {old_best:.6f} → {metric:.6f}"
                )
                logger.info(f"Saved to: {self.best_path}")
            
            return True
        
        return False
    
    def get_state(self) -> Dict[str, Any]:
        """Get state for checkpointing."""
        return {
            'best_value': self.best_value,
            'best_epoch': self.best_epoch,
            'best_path': str(self.best_path) if self.best_path else None
        }
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        self.best_value = state.get('best_value', self.best_value)
        self.best_epoch = state.get('best_epoch', 0)
        if state.get('best_path'):
            self.best_path = Path(state['best_path'])


class MetricTracker(Callback):
    """
    Simple metric tracker - records history over epochs.
    
    Features:
    - Track multiple metrics
    - Get best value/epoch for each metric
    - Easy history access
    
    Example:
        >>> tracker = MetricTracker()
        >>> 
        >>> for epoch in range(10):
        ...     train_loss = 5.0 - epoch * 0.5
        ...     val_loss = 5.5 - epoch * 0.4
        ...     
        ...     tracker.update({
        ...         'train_loss': train_loss,
        ...         'val_loss': val_loss
        ...     })
        >>> 
        >>> print(f"Best val loss: {tracker.get_best('val_loss', mode='min')}")
        >>> print(f"Final train loss: {tracker.get_last('train_loss')}")
    
    Attributes:
        history: Dictionary mapping metric names to value lists
    """
    
    def __init__(self):
        """Initialize metric tracker."""
        super().__init__()
        self.history: Dict[str, List[float]] = {}
    
    def update(self, metrics: Dict[str, float]) -> None:
        """
        Update tracker with new metric values.
        
        Args:
            metrics: Dictionary of metric name -> value
        
        Example:
            >>> tracker = MetricTracker()
            >>> tracker.update({'loss': 3.5, 'bleu': 0.25})
            >>> tracker.update({'loss': 3.2, 'bleu': 0.28})
        """
        for name, value in metrics.items():
            if name not in self.history:
                self.history[name] = []
            self.history[name].append(value)
    
    def get_best(self, metric_name: str, mode: str = 'min') -> Tuple[float, int]:
        """
        Get best value and epoch for a metric.
        
        Args:
            metric_name: Name of metric to check
            mode: 'min' or 'max'
        
        Returns:
            Tuple of (best_value, best_epoch)
        
        Example:
            >>> tracker = MetricTracker()
            >>> tracker.update({'loss': 5.0})
            >>> tracker.update({'loss': 3.5})
            >>> tracker.update({'loss': 4.0})
            >>> best_val, best_epoch = tracker.get_best('loss', mode='min')
            >>> print(f"Best loss: {best_val} at epoch {best_epoch}")
            Best loss: 3.5 at epoch 1
        """
        if metric_name not in self.history:
            raise KeyError(f"Metric '{metric_name}' not found in history")
        
        values = self.history[metric_name]
        if mode == 'min':
            best_idx = values.index(min(values))
        else:
            best_idx = values.index(max(values))
        
        return values[best_idx], best_idx
    
    def get_last(self, metric_name: str) -> float:
        """
        Get most recent value for a metric.
        
        Args:
            metric_name: Name of metric
        
        Returns:
            float: Last value
        
        Example:
            >>> tracker = MetricTracker()
            >>> tracker.update({'loss': 5.0})
            >>> tracker.update({'loss': 3.5})
            >>> print(tracker.get_last('loss'))
            3.5
        """
        if metric_name not in self.history:
            raise KeyError(f"Metric '{metric_name}' not found in history")
        
        return self.history[metric_name][-1]
    
    def get_history(self, metric_name: str) -> List[float]:
        """
        Get full history for a metric.
        
        Args:
            metric_name: Name of metric
        
        Returns:
            List of values over time
        
        Example:
            >>> tracker = MetricTracker()
            >>> tracker.update({'loss': 5.0})
            >>> tracker.update({'loss': 3.5})
            >>> print(tracker.get_history('loss'))
            [5.0, 3.5]
        """
        if metric_name not in self.history:
            raise KeyError(f"Metric '{metric_name}' not found in history")
        
        return self.history[metric_name].copy()
    
    def get_state(self) -> Dict[str, Any]:
        """Get state for checkpointing."""
        return {'history': self.history}
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        self.history = state.get('history', {})


# Factory function for creating callback combinations
def create_training_callbacks(
    optimizer: optim.Optimizer,
    save_dir: str = 'checkpoints',
    early_stopping_patience: int = 5,
    lr_scheduler_patience: int = 2,
    mode: str = 'min'
) -> Tuple[EarlyStopping, LRScheduler, BestModelSaver, MetricTracker]:
    """
    Create standard set of training callbacks.
    
    Args:
        optimizer: PyTorch optimizer
        save_dir: Directory to save checkpoints
        early_stopping_patience: Epochs to wait for early stopping
        lr_scheduler_patience: Epochs to wait for LR reduction
        mode: 'min' for loss, 'max' for accuracy
    
    Returns:
        Tuple of (early_stopping, lr_scheduler, best_saver, metric_tracker)
    
    Example:
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        >>> early_stop, lr_sched, saver, tracker = create_training_callbacks(
        ...     optimizer=optimizer,
        ...     save_dir='checkpoints',
        ...     early_stopping_patience=5,
        ...     lr_scheduler_patience=2
        ... )
        >>> 
        >>> for epoch in range(100):
        ...     val_loss = train_and_validate()
        ...     
        ...     # Update all callbacks
        ...     tracker.update({'val_loss': val_loss})
        ...     lr_sched.step(val_loss)
        ...     saver.step(val_loss, model, optimizer, epoch)
        ...     
        ...     if early_stop.step(val_loss, model):
        ...         break
    """
    early_stopping = EarlyStopping(
        patience=early_stopping_patience,
        mode=mode,
        verbose=True
    )
    
    lr_scheduler = LRScheduler(
        optimizer=optimizer,
        mode=mode,
        factor=0.5,
        patience=lr_scheduler_patience,
        verbose=True  # Our wrapper handles verbose logging
    )
    
    best_saver = BestModelSaver(
        save_dir=save_dir,
        mode=mode,
        prefix='best',
        verbose=True
    )
    
    metric_tracker = MetricTracker()
    
    return early_stopping, lr_scheduler, best_saver, metric_tracker
