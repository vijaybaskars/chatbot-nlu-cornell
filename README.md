# Chatbot NLU with Cornell Movie Dialogues Corpus

A deep learning project implementing sequence-to-sequence LSTM models with and without attention mechanisms for natural language understanding and dialogue generation.

## 🎯 Project Overview

This project builds a chatbot trained on the Cornell Movie Dialogues Corpus, implementing:
1. **Baseline Seq2Seq LSTM** - Encoder-decoder architecture without attention
2. **Seq2Seq LSTM with Attention** - Enhanced model with Bahdanau attention mechanism
3. Comprehensive comparison and analysis of both approaches

## 🚀 Setup Instructions

### Prerequisites
- Python 3.10+
- macOS (M1/M2/M3/M4) or any system with PyTorch support

### Installation

1. **Create virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Verify installation**
```bash
python verify_setup.py
```

4. **Login to W&B**
```bash
wandb login
```

## 📊 Experiment Tracking

This project uses Weights & Biases for experiment tracking.
View experiments at: https://wandb.ai

## 📝 Configuration

Edit `config.yaml` to customize model and training parameters.

## 🛠️ Development Phases

- [x] Phase 0: Project setup ✅
- [ ] Phase 1: Data pipeline
- [ ] Phase 2: Baseline model
- [ ] Phase 3: Attention mechanism
- [ ] Phase 4: Optimization
- [ ] Phase 5: Deployment

## 📄 License

MIT License
