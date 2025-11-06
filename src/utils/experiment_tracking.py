"""
Weights & Biases experiment tracking integration
"""
import wandb
from typing import Optional, Dict, Any, Union
import torch.nn as nn
from pathlib import Path


class WandbTracker:
    """
    Weights & Biases experiment tracker for ML projects.
    """
    
    def __init__(
        self,
        project_name: str,
        experiment_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[list] = None,
        notes: Optional[str] = None,
        enabled: bool = True
    ):
        """Initialize W&B tracker."""
        self.enabled = enabled
        
        if self.enabled:
            self.run = wandb.init(
                project=project_name,
                name=experiment_name,
                config=config,
                tags=tags or [],
                notes=notes,
                reinit=True
            )
            print(f"✓ W&B initialized: {self.run.url}")
        else:
            print("⚠ W&B disabled (running in offline mode)")
            self.run = None
    
    def log_metrics(
        self,
        metrics: Dict[str, Union[float, int]],
        step: Optional[int] = None,
        commit: bool = True
    ):
        """Log metrics to W&B."""
        if self.enabled:
            wandb.log(metrics, step=step, commit=commit)
    
    def log_model_graph(
        self,
        model: nn.Module,
        input_shape: tuple,
        log_freq: int = 100
    ):
        """Log model architecture and watch gradients."""
        if self.enabled:
            wandb.watch(model, log='all', log_freq=log_freq, log_graph=True)
            print(f"✓ Watching model with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    def log_artifact(
        self,
        artifact_path: str,
        artifact_name: str,
        artifact_type: str = 'model',
        aliases: Optional[list] = None,
        metadata: Optional[Dict] = None
    ):
        """Log an artifact to W&B."""
        if self.enabled:
            artifact = wandb.Artifact(
                name=artifact_name,
                type=artifact_type,
                metadata=metadata or {}
            )
            
            if Path(artifact_path).is_file():
                artifact.add_file(artifact_path)
            elif Path(artifact_path).is_dir():
                artifact.add_dir(artifact_path)
            else:
                print(f"⚠ Warning: {artifact_path} not found")
                return
            
            wandb.log_artifact(artifact, aliases=aliases or ['latest'])
            print(f"✓ Artifact '{artifact_name}' logged")
    
    def log_table(self, table_name: str, columns: list, data: list):
        """Log a table of data to W&B."""
        if self.enabled:
            table = wandb.Table(columns=columns, data=data)
            wandb.log({table_name: table})
    
    def log_image(
        self,
        key: str,
        image_path: str,
        caption: Optional[str] = None,
        step: Optional[int] = None
    ):
        """Log an image to W&B."""
        if self.enabled:
            wandb.log({key: wandb.Image(image_path, caption=caption)}, step=step)
    
    def log_summary(self, summary_dict: Dict[str, Any]):
        """Log summary metrics."""
        if self.enabled:
            for key, value in summary_dict.items():
                wandb.run.summary[key] = value
    
    def finish(self):
        """Clean up and finish the W&B run."""
        if self.enabled:
            wandb.finish()
            print("✓ W&B run finished")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish()


def create_tracker(
    project_name: str = "chatbot-nlu-cornell",
    experiment_name: Optional[str] = None,
    config: Optional[Dict] = None,
    tags: Optional[list] = None,
    notes: Optional[str] = None,
    enabled: bool = True
) -> WandbTracker:
    """Convenience function to create a W&B tracker."""
    return WandbTracker(
        project_name=project_name,
        experiment_name=experiment_name,
        config=config,
        tags=tags,
        notes=notes,
        enabled=enabled
    )
