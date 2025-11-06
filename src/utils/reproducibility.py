"""
Reproducibility utilities for deterministic training
"""
import random
import numpy as np
import torch
import os


def set_seed(seed=42):
    """
    Set seeds for reproducibility across all random number generators.
    
    Args:
        seed: Integer seed value
    """
    print(f"Setting random seed to {seed}")
    
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    
    # CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU
        # Make CUDA operations deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # MPS (Apple Silicon)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    
    # Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_reproducibility_info():
    """
    Get information about reproducibility settings.
    
    Returns:
        dict: Current reproducibility configuration
    """
    info = {
        'pytorch_version': torch.__version__,
        'cuda_deterministic': None,
        'cudnn_benchmark': None,
        'python_hash_seed': os.environ.get('PYTHONHASHSEED', 'Not set')
    }
    
    if torch.cuda.is_available():
        info['cuda_deterministic'] = torch.backends.cudnn.deterministic
        info['cudnn_benchmark'] = torch.backends.cudnn.benchmark
    
    return info


if __name__ == "__main__":
    # Test reproducibility
    print("="*50)
    print("Reproducibility Test")
    print("="*50)
    
    set_seed(42)
    
    # Test random number generation
    print("\nRandom number generation test (should be same each time):")
    print(f"Python random: {random.random()}")
    print(f"NumPy random: {np.random.rand()}")
    print(f"PyTorch random: {torch.rand(1).item()}")
    
    info = get_reproducibility_info()
    print(f"\nReproducibility Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
