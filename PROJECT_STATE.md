# Chatbot NLU Cornell - Project State

**Last Updated:** Thu Nov  6 23:13:03 IST 2025
**Current Phase:** Phase 1 Complete → Starting Phase 2
**Git Tag:** v0.2-data-pipeline

## Environment
- Python: 3.13
- PyTorch: 2.9.0
- Device: Apple M4 (MPS)
- Virtual Environment: venv/

## Phase 1 Status: ✅ COMPLETE

### Data Pipeline
- Corpus: Cornell Movie Dialogues
- Lines: 304,446
- Conversations: 83,097
- Pairs: 122,060 (filtered)
- Vocabulary: 10,004 words
- Train/Val/Test: 97,648 / 12,206 / 12,206

### Files Generated
- data/processed/vocab.pkl (vocabulary)
- data/raw/cornell_movie_dialogs/ (corpus files)

### Modules Working
- src/data/download.py ✅
- src/data/preprocessing.py ✅
- src/data/dataset.py ✅
- scripts/prepare_data.py ✅

## Phase 2 Ready
- [ ] Encoder module
- [ ] Attention mechanism
- [ ] Decoder module
- [ ] Seq2Seq wrapper
- [ ] Training loop
- [ ] Evaluation metrics

## Quick Start Commands
```bash
# Activate environment
source venv/bin/activate

# Test vocabulary
python -c "from src.data.preprocessing import Vocabulary; vocab = Vocabulary.load('data/processed/vocab.pkl'); print(f'{len(vocab)} words')"

# Test DataLoader
python -m src.data.dataset
```
