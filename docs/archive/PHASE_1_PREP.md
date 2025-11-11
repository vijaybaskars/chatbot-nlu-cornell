# Preparation for Phase 1: Data Pipeline

## Phase 1 Overview

**Objective:** Build a robust data processing pipeline for the Cornell Movie Dialogues Corpus

**Estimated Time:** 4-5 hours

## What We'll Build

### 1. Data Download Module
- Download Cornell corpus automatically
- Verify data integrity
- Extract and organize files

### 2. Data Exploration
- Jupyter notebook for analysis
- Understand dialogue structure
- Analyze vocabulary distribution
- Examine length patterns

### 3. Preprocessing Pipeline
- Text cleaning and normalization
- Tokenization using NLTK
- Create conversation pairs
- Filter by quality/length

### 4. Vocabulary Management
- Build vocabulary from training data
- Handle special tokens (PAD, SOS, EOS, UNK)
- Top-K most frequent words
- Save/load functionality

### 5. PyTorch Dataset & DataLoaders
- Custom Dataset class
- Collate function for batching
- Train/validation/test splits
- Efficient data loading

### 6. Testing
- Unit tests for preprocessing
- Data quality checks
- Ensure no data leakage

## Prerequisites (Already Complete ✅)

- [x] Virtual environment setup
- [x] PyTorch installed with MPS support
- [x] NLTK installed and data downloaded
- [x] Configuration system ready
- [x] Utility modules available
- [x] Git repository initialized

## Files We'll Create in Phase 1
```
src/data/
├── download.py           # Download Cornell corpus
├── preprocessing.py      # Text cleaning, vocabulary
├── dataset.py           # PyTorch Dataset/DataLoader

notebooks/
├── 01_data_exploration.ipynb

tests/
├── test_preprocessing.py
├── test_dataset.py
```

## Key Decisions to Make

1. **Vocabulary size:** 10,000 words (configurable)
2. **Max sequence length:** 20 tokens (configurable)
3. **Minimum sequence length:** 3 tokens
4. **Train/val/test split:** 80/10/10
5. **Tokenization:** NLTK word_tokenize
6. **Text normalization:** Lowercase, punctuation handling

## Success Criteria

- [ ] Cornell corpus downloaded successfully
- [ ] Data statistics documented
- [ ] Preprocessing pipeline working
- [ ] Vocabulary created and saved
- [ ] DataLoaders producing batches correctly
- [ ] Unit tests passing
- [ ] Git commit with tag v0.2-data-pipeline

## Estimated Breakdown

1. Download & exploration: 1 hour
2. Preprocessing pipeline: 1.5 hours
3. Vocabulary management: 1 hour
4. Dataset/DataLoader: 1 hour
5. Testing & documentation: 0.5 hours

**Total:** 4-5 hours

## Ready to Start?

✅ Phase 0 complete
✅ All systems verified
✅ M4 MPS working
✅ W&B configured

**Next:** Start a new chat for Phase 1 with this project's memory loaded.

---

**Good luck with Phase 1!** 🚀
