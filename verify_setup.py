"""
Phase 0 Setup Verification Script - Updated for PyTorch 2.5+
"""
import sys
from pathlib import Path

def check_structure():
    """Verify project structure"""
    required_dirs = [
        'data/raw', 'data/processed', 'data/splits',
        'src/data', 'src/models', 'src/training', 'src/utils',
        'notebooks', 'tests', 'experiments/logs', 'checkpoints'
    ]
    
    missing = []
    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            missing.append(dir_path)
    
    return missing

def check_files():
    """Verify required files exist"""
    required_files = [
        'config.yaml', 'requirements.txt', 'README.md', '.gitignore',
        'src/__init__.py', 'src/config.py',
        'src/utils/__init__.py', 'src/utils/device.py',
        'src/utils/reproducibility.py', 'src/utils/logger.py',  # Changed from logging.py
        'src/utils/experiment_tracking.py'
    ]
    
    missing = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing.append(file_path)
    
    return missing

def check_imports():
    """Verify imports work"""
    try:
        import torch
        import numpy
        import pandas
        import yaml
        import nltk
        import wandb
        return True, None
    except ImportError as e:
        return False, str(e)

def check_pytorch_version():
    """Check PyTorch version and MPS support"""
    try:
        import torch
        version = torch.__version__
        
        # Check if version is 2.5.0 or higher
        major, minor = map(int, version.split('.')[:2])
        if major < 2 or (major == 2 and minor < 5):
            return False, f"PyTorch {version} is too old. Need 2.5.0+"
        
        # Check MPS
        mps_available = torch.backends.mps.is_available()
        if not mps_available:
            return True, "PyTorch installed but MPS not available (will use CPU)"
        
        return True, f"PyTorch {version} with MPS support"
    except Exception as e:
        return False, str(e)

def check_custom_modules():
    """Verify custom modules can be imported"""
    try:
        from src.config import Config
        from src.utils.device import get_device
        from src.utils.reproducibility import set_seed
        from src.utils.logger import setup_logger  # Changed from logging
        from src.utils.experiment_tracking import create_tracker
        return True, None
    except ImportError as e:
        return False, str(e)

def main():
    print("="*60)
    print("Phase 0 Setup Verification (Updated)")
    print("="*60)
    
    # Check structure
    print("\n1. Checking project structure...")
    missing_dirs = check_structure()
    if missing_dirs:
        print(f"  ❌ Missing directories: {', '.join(missing_dirs)}")
    else:
        print("  ✅ All directories present")
    
    # Check files
    print("\n2. Checking required files...")
    missing_files = check_files()
    if missing_files:
        print(f"  ❌ Missing files: {', '.join(missing_files)}")
    else:
        print("  ✅ All files present")
    
    # Check imports
    print("\n3. Checking package imports...")
    imports_ok, import_error = check_imports()
    if imports_ok:
        print("  ✅ All packages importable")
    else:
        print(f"  ❌ Import error: {import_error}")
    
    # Check PyTorch version
    print("\n4. Checking PyTorch version and MPS...")
    pytorch_ok, pytorch_msg = check_pytorch_version()
    if pytorch_ok:
        print(f"  ✅ {pytorch_msg}")
    else:
        print(f"  ❌ {pytorch_msg}")
    
    # Check custom modules
    print("\n5. Checking custom modules...")
    modules_ok, module_error = check_custom_modules()
    if modules_ok:
        print("  ✅ All custom modules importable")
    else:
        print(f"  ❌ Module error: {module_error}")
    
    # Check PyTorch device
    print("\n6. Checking PyTorch device support...")
    try:
        import torch
        from src.utils.device import get_device
        device = get_device()
        print(f"  ✅ Device available: {device}")
    except Exception as e:
        print(f"  ❌ Device check failed: {e}")
    
    # Check W&B
    print("\n7. Checking W&B integration...")
    try:
        import wandb
        if wandb.api.api_key:
            print(f"  ✅ W&B authenticated (version {wandb.__version__})")
        else:
            print(f"  ⚠️  W&B installed but not logged in (run: wandb login)")
    except Exception as e:
        print(f"  ❌ W&B check failed: {e}")
    
    # Summary
    print("\n" + "="*60)
    all_ok = (not missing_dirs and not missing_files and 
              imports_ok and modules_ok and pytorch_ok)
    
    if all_ok:
        print("✅ Phase 0 Setup Complete!")
        print("\nNext steps:")
        print("  1. Login to W&B: wandb login")
        print("  2. Review config.yaml")
        print("  3. Start Phase 1: Data Pipeline")
        print("  4. Run: git status")
        return 0
    else:
        print("❌ Setup incomplete. Please fix the issues above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
