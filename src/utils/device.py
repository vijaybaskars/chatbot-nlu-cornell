"""
Device selection utility for cross-platform compatibility
"""
import torch


def get_device(force_device=None):
    """
    Automatically detect and return the best available device.
    
    Args:
        force_device: Optional string to force specific device ('cpu', 'cuda', 'mps')
    
    Returns:
        torch.device: The selected device
    """
    if force_device:
        device = torch.device(force_device)
        print(f"Using forced device: {device}")
        return device
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon (MPS)")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    return device


def get_device_info():
    """
    Get detailed information about available devices.
    
    Returns:
        dict: Device information
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'mps_available': torch.backends.mps.is_available(),
        'device_count': 0,
        'devices': []
    }
    
    if torch.cuda.is_available():
        info['device_count'] = torch.cuda.device_count()
        for i in range(info['device_count']):
            info['devices'].append({
                'id': i,
                'name': torch.cuda.get_device_name(i),
                'memory': torch.cuda.get_device_properties(i).total_memory
            })
    elif torch.backends.mps.is_available():
        info['device_count'] = 1
        info['devices'].append({
            'id': 0,
            'name': 'Apple MPS',
            'memory': 'Unified Memory'
        })
    
    return info


if __name__ == "__main__":
    # Test device detection
    print("="*50)
    print("Device Detection Test")
    print("="*50)
    
    device = get_device()
    print(f"\nSelected device: {device}")
    
    info = get_device_info()
    print(f"\nDevice Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
