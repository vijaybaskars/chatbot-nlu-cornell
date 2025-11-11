# Quick Start Guide

## For New Setup (First Time)
```bash
# 1. Clone/Navigate to project
cd chatbot-nlu-cornell

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Login to W&B
wandb login

# 5. Verify setup
python verify_setup.py
```

## Daily Workflow
```bash
# Activate environment
source venv/bin/activate

# Check device
python src/utils/device.py

# Run experiments (later phases)
python train.py

# Deactivate when done
deactivate
```

## Common Commands
```bash
# View configuration
python src/config.py

# Test reproducibility
python src/utils/reproducibility.py

# Check git status
git status

# View commits
git log --oneline --graph

# View tags
git tag
```

## Project Structure
```
chatbot-nlu-cornell/
├── config.yaml              # Main configuration
├── src/
│   ├── config.py           # Config loader
│   ├── utils/              # Utility modules
│   ├── data/               # Data processing (Phase 1)
│   ├── models/             # Model architectures (Phase 2+)
│   └── training/           # Training code (Phase 2+)
├── data/                   # Data storage
├── experiments/            # Experiment logs
├── checkpoints/            # Model checkpoints
└── tests/                  # Unit tests
```

## Troubleshooting

### Virtual Environment Issues
```bash
deactivate
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Device Not Detected
```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

### W&B Issues
```bash
wandb login
wandb verify
```

## Getting Help

- Check PHASE_X_SUMMARY.md for each phase
- Review module docstrings: `python -c "import src.config; help(src.config)"`
- Check git history: `git log`
