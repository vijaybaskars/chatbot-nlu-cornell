"""
Logging utilities for training and experiments
Note: Renamed from logging.py to avoid conflict with standard library
"""
import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(name, log_file=None, level=logging.INFO):
    """
    Set up a logger with console and optional file output.
    
    Args:
        name: Logger name
        log_file: Optional path to log file
        level: Logging level
    
    Returns:
        logging.Logger: Configured logger
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_experiment_logger(experiment_name):
    """
    Create a logger for a specific experiment.
    
    Args:
        experiment_name: Name of the experiment
    
    Returns:
        logging.Logger: Configured logger
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f"experiments/logs/{experiment_name}_{timestamp}.log"
    
    return setup_logger(experiment_name, log_file)


class MetricsLogger:
    """Logger for tracking training metrics"""
    
    def __init__(self, log_dir="experiments/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = []
    
    def log(self, epoch, metrics_dict):
        """
        Log metrics for an epoch.
        
        Args:
            epoch: Epoch number
            metrics_dict: Dictionary of metrics
        """
        entry = {'epoch': epoch, **metrics_dict}
        self.metrics.append(entry)
    
    def save(self, filename):
        """
        Save metrics to file.
        
        Args:
            filename: Name of file to save metrics
        """
        import json
        
        filepath = self.log_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        print(f"Metrics saved to {filepath}")
    
    def get_best_epoch(self, metric_name, mode='min'):
        """
        Get the best epoch based on a metric.
        
        Args:
            metric_name: Name of metric to use
            mode: 'min' or 'max'
        
        Returns:
            dict: Best epoch information
        """
        if not self.metrics:
            return None
        
        if mode == 'min':
            best = min(self.metrics, key=lambda x: x.get(metric_name, float('inf')))
        else:
            best = max(self.metrics, key=lambda x: x.get(metric_name, float('-inf')))
        
        return best


if __name__ == "__main__":
    # Test logging
    print("="*50)
    print("Logging Test")
    print("="*50)
    
    # Test basic logger
    logger = setup_logger("test_logger", "experiments/logs/test.log")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    
    # Test experiment logger
    exp_logger = get_experiment_logger("test_experiment")
    exp_logger.info("Experiment started")
    
    # Test metrics logger
    metrics_logger = MetricsLogger()
    metrics_logger.log(1, {'loss': 0.5, 'accuracy': 0.8})
    metrics_logger.log(2, {'loss': 0.4, 'accuracy': 0.85})
    metrics_logger.log(3, {'loss': 0.35, 'accuracy': 0.87})
    metrics_logger.save("test_metrics.json")
    
    best = metrics_logger.get_best_epoch('loss', mode='min')
    print(f"\nBest epoch: {best}")
