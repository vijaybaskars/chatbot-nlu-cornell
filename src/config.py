"""
Configuration management
"""
import yaml
from pathlib import Path
from typing import Any, Dict


class Config:
    """Configuration class with dot notation access"""
    
    def __init__(self, config_dict):
        """
        Initialize configuration from dictionary.
        
        Args:
            config_dict: Dictionary containing configuration
        """
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
    
    def __repr__(self):
        return f"Config({self.__dict__})"
    
    def to_dict(self):
        """Convert config back to dictionary"""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result
    
    def get(self, key, default=None):
        """Get configuration value with default"""
        return getattr(self, key, default)
    
    @classmethod
    def from_yaml(cls, yaml_path):
        """
        Load configuration from YAML file.
        
        Args:
            yaml_path: Path to YAML file
        
        Returns:
            Config: Configuration object
        """
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)
    
    def save(self, yaml_path):
        """
        Save configuration to YAML file.
        
        Args:
            yaml_path: Path to save YAML file
        """
        Path(yaml_path).parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
        print(f"Configuration saved to {yaml_path}")
    
    def update(self, updates_dict):
        """
        Update configuration with new values.
        
        Args:
            updates_dict: Dictionary of updates
        """
        for key, value in updates_dict.items():
            if hasattr(self, key) and isinstance(getattr(self, key), Config):
                getattr(self, key).update(value)
            else:
                setattr(self, key, value if not isinstance(value, dict) else Config(value))
    
    def print_config(self, indent=0):
        """Print configuration in readable format"""
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                print("  " * indent + f"{key}:")
                value.print_config(indent + 1)
            else:
                print("  " * indent + f"{key}: {value}")


def load_config(config_path="config.yaml"):
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Config: Configuration object
    """
    return Config.from_yaml(config_path)


if __name__ == "__main__":
    # Test configuration
    print("="*50)
    print("Configuration Test")
    print("="*50)
    
    # Load config
    config = load_config("config.yaml")
    
    # Test dot notation access
    print(f"\nProject name: {config.project.name}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Learning rate: {config.training.learning_rate}")
    
    # Print full config
    print("\nFull Configuration:")
    print("="*50)
    config.print_config()
