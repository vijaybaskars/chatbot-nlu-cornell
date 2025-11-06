"""Simple test to verify all imports work"""
import sys

print("Testing imports...")
print("=" * 60)

# Test 1: Config
try:
    from src.config import Config, load_config
    print("✅ 1. Config module imported")
except Exception as e:
    print(f"❌ 1. Config import failed: {e}")

# Test 2: Device
try:
    from src.utils.device import get_device, get_device_info
    print("✅ 2. Device module imported")
except Exception as e:
    print(f"❌ 2. Device import failed: {e}")

# Test 3: Reproducibility
try:
    from src.utils.reproducibility import set_seed, get_reproducibility_info
    print("✅ 3. Reproducibility module imported")
except Exception as e:
    print(f"❌ 3. Reproducibility import failed: {e}")

# Test 4: Logger
try:
    from src.utils.logger import setup_logger, get_experiment_logger, MetricsLogger
    print("✅ 4. Logger module imported")
    print(f"   - setup_logger: {setup_logger}")
    print(f"   - get_experiment_logger: {get_experiment_logger}")
    print(f"   - MetricsLogger: {MetricsLogger}")
except Exception as e:
    print(f"❌ 4. Logger import failed: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Experiment Tracking
try:
    from src.utils.experiment_tracking import create_tracker, WandbTracker
    print("✅ 5. Experiment tracking module imported")
except Exception as e:
    print(f"❌ 5. Experiment tracking import failed: {e}")

print("=" * 60)
print("\nAll critical imports tested!")
