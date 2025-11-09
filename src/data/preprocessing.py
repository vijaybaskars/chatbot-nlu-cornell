"""
Text preprocessing and vocabulary management
FIXED - Proper logging imports
"""
import re
import json
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from collections import Counter
import logging as log  # Use alias to avoid conflict

import nltk
from nltk.tokenize import word_tokenize

logger = log.getLogger(__name__)

# Ensure NLTK data is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class TextPreprocessor:
    """Text cleaning and normalization"""
    
    def __init__(self, lowercase: bool = True, 
                 remove_punctuation: bool = False):
        """
        Args:
            lowercase: Convert text to lowercase
            remove_punctuation: Remove all punctuation
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove punctuation if specified
        if self.remove_punctuation:
            text = re.sub(r'[^\w\s]', '', text)
        
        return text

#    def tokenize(self, text: str) -> List[str]:
#        """
#        Tokenize text into words
#        
#        Args:
#            text: Text to tokenize
#            
#        Returns:
#            List of tokens
#        """
#        text = self.clean_text(text)
#        tokens = word_tokenize(text)
#        return tokens

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words
        
        CRITICAL FIX: Fix contractions before tokenization to prevent fragmentation.
        Before: "don't" → ["do", "n't"] ❌ Model can't learn fragmented words
        After:  "don't" → ["dont"]      ✅ Model learns coherent words
        
        Args:
            text: Text to tokenize
        Returns:
            List of tokens
        """
        # First apply existing cleaning
        text = self.clean_text(text)
        
        # CRITICAL FIX: Replace contractions BEFORE tokenization
        # This prevents word_tokenize from splitting them incorrectly
        contractions = {
            # Negations (most common in movie dialogues)
            "don't": "dont",
            "can't": "cant",
            "won't": "wont",
            "shouldn't": "shouldnt",
            "wouldn't": "wouldnt",
            "couldn't": "couldnt",
            "doesn't": "doesnt",
            "didn't": "didnt",
            "isn't": "isnt",
            "aren't": "arent",
            "wasn't": "wasnt",
            "weren't": "werent",
            "hasn't": "hasnt",
            "haven't": "havent",
            "hadn't": "hadnt",
            
            # Contractions with am/are/is
            "i'm": "im",
            "you're": "youre",
            "he's": "hes",
            "she's": "shes",
            "it's": "its",
            "we're": "were",
            "they're": "theyre",
            
            # Contractions with have
            "i've": "ive",
            "you've": "youve",
            "we've": "weve",
            "they've": "theyve",
            
            # Contractions with will
            "i'll": "ill",
            "you'll": "youll",
            "he'll": "hell",
            "she'll": "shell",
            "we'll": "well",
            "they'll": "theyll",
            
            # Contractions with would
            "i'd": "id",
            "you'd": "youd",
            "he'd": "hed",
            "she'd": "shed",
            "we'd": "wed",
            "they'd": "theyd",
            
            # Question words
            "what's": "whats",
            "where's": "wheres",
            "who's": "whos",
            "how's": "hows",
            "that's": "thats",
            "there's": "theres",
        }
        
        # Apply all contraction replacements
        for old_form, new_form in contractions.items():
            text = text.replace(old_form, new_form)
        
        # Now tokenize the fixed text
        tokens = word_tokenize(text)
        return tokens

class Vocabulary:
    """Vocabulary management with special tokens"""
    
    def __init__(self, 
                 pad_token: str = "<PAD>",
                 sos_token: str = "<SOS>",
                 eos_token: str = "<EOS>",
                 unk_token: str = "<UNK>"):
        """
        Args:
            pad_token: Padding token
            sos_token: Start of sequence token
            eos_token: End of sequence token
            unk_token: Unknown token
        """
        self.pad_token = pad_token
        self.sos_token = sos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        
        # Initialize mappings
        self.word2idx = {}
        self.idx2word = {}
        self.word2count = Counter()
        
        # Add special tokens
        self._add_word(pad_token)
        self._add_word(sos_token)
        self._add_word(eos_token)
        self._add_word(unk_token)
        
        # Store special token indices
        self.pad_idx = self.word2idx[pad_token]
        self.sos_idx = self.word2idx[sos_token]
        self.eos_idx = self.word2idx[eos_token]
        self.unk_idx = self.word2idx[unk_token]
    
    def _add_word(self, word: str):
        """Add a word to vocabulary"""
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
    
    def add_sentence(self, sentence: List[str]):
        """Add all words from a sentence to vocabulary"""
        for word in sentence:
            self.word2count[word] += 1
            self._add_word(word)
    
    def build_from_sentences(self, sentences: List[List[str]], 
                            max_size: Optional[int] = None,
                            min_freq: int = 1):
        """
        Build vocabulary from list of tokenized sentences
        
        Args:
            sentences: List of tokenized sentences
            max_size: Maximum vocabulary size (None for unlimited)
            min_freq: Minimum word frequency to include
        """
        # Count all words
        word_freq = Counter()
        for sentence in sentences:
            word_freq.update(sentence)
        
        # Filter by frequency
        if min_freq > 1:
            word_freq = {word: count for word, count in word_freq.items() 
                        if count >= min_freq}
        
        # Sort by frequency
        sorted_words = sorted(word_freq.items(), 
                            key=lambda x: x[1], 
                            reverse=True)
        
        # Limit vocabulary size
        if max_size is not None:
            sorted_words = sorted_words[:max_size]
        
        # Add words to vocabulary
        for word, count in sorted_words:
            self.word2count[word] = count
            self._add_word(word)
        
        logger.info(f"Built vocabulary: {len(self)} words")
        logger.info(f"  - Total word occurrences: {sum(word_freq.values()):,}")
        logger.info(f"  - Unique words in corpus: {len(word_freq):,}")
        logger.info(f"  - Words in vocabulary: {len(self) - 4:,} (+ 4 special tokens)")
    
    def encode(self, sentence: List[str], 
               add_sos: bool = False, 
               add_eos: bool = False) -> List[int]:
        """
        Convert sentence to indices
        
        Args:
            sentence: List of tokens
            add_sos: Add start of sequence token
            add_eos: Add end of sequence token
            
        Returns:
            List of indices
        """
        indices = []
        
        if add_sos:
            indices.append(self.sos_idx)
        
        for word in sentence:
            indices.append(self.word2idx.get(word, self.unk_idx))
        
        if add_eos:
            indices.append(self.eos_idx)
        
        return indices
    
    def decode(self, indices: List[int], 
               remove_special: bool = True) -> List[str]:
        """
        Convert indices back to words
        
        Args:
            indices: List of indices
            remove_special: Remove special tokens from output
            
        Returns:
            List of tokens
        """
        special_indices = {self.pad_idx, self.sos_idx, 
                         self.eos_idx, self.unk_idx}
        
        words = []
        for idx in indices:
            if remove_special and idx in special_indices:
                continue
            words.append(self.idx2word.get(idx, self.unk_token))
        
        return words
    
    def __len__(self) -> int:
        """Return vocabulary size"""
        return len(self.word2idx)
    
    def save(self, path: str):
        """Save vocabulary to file"""
        save_dict = {
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'word2count': dict(self.word2count),
            'special_tokens': {
                'pad': self.pad_token,
                'sos': self.sos_token,
                'eos': self.eos_token,
                'unk': self.unk_token
            }
        }
        
        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)
        
        logger.info(f"Vocabulary saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'Vocabulary':
        """Load vocabulary from file"""
        with open(path, 'rb') as f:
            save_dict = pickle.load(f)
        
        # Create instance
        vocab = cls(
            pad_token=save_dict['special_tokens']['pad'],
            sos_token=save_dict['special_tokens']['sos'],
            eos_token=save_dict['special_tokens']['eos'],
            unk_token=save_dict['special_tokens']['unk']
        )
        
        # Restore mappings
        vocab.word2idx = save_dict['word2idx']
        vocab.idx2word = save_dict['idx2word']
        vocab.word2count = Counter(save_dict['word2count'])
        
        logger.info(f"Vocabulary loaded from {path} ({len(vocab)} words)")
        
        return vocab


def load_cornell_data(file_paths: Dict[str, Path]) -> Tuple[Dict, List]:
    """
    Load Cornell corpus data
    
    Args:
        file_paths: Dictionary with paths to corpus files
        
    Returns:
        Tuple of (lines_dict, conversations_list)
    """
    # Load movie lines
    lines = {}
    with open(file_paths['movie_lines'], 'r', encoding='iso-8859-1') as f:
        for line in f:
            parts = line.strip().split(' +++$+++ ')
            if len(parts) == 5:
                lines[parts[0]] = parts[4]  # line_id -> text
    
    # Load conversations
    conversations = []
    with open(file_paths['movie_conversations'], 'r', encoding='iso-8859-1') as f:
        for line in f:
            parts = line.strip().split(' +++$+++ ')
            if len(parts) == 4:
                line_ids = eval(parts[3])
                conversations.append(line_ids)
    
    logger.info(f"Loaded {len(lines)} lines and {len(conversations)} conversations")
    
    return lines, conversations


def create_conversation_pairs(lines: Dict[str, str], 
                              conversations: List[List[str]],
                              preprocessor: TextPreprocessor) -> List[Tuple[List[str], List[str]]]:
    """
    Create input-output pairs from conversations
    
    Args:
        lines: Dictionary mapping line_id to text
        conversations: List of conversations (lists of line_ids)
        preprocessor: TextPreprocessor instance
        
    Returns:
        List of (input_tokens, output_tokens) pairs
    """
    pairs = []
    
    for conversation in conversations:
        # Create pairs from consecutive utterances
        for i in range(len(conversation) - 1):
            input_line_id = conversation[i]
            output_line_id = conversation[i + 1]
            
            if input_line_id in lines and output_line_id in lines:
                input_text = lines[input_line_id]
                output_text = lines[output_line_id]
                
                # Tokenize
                input_tokens = preprocessor.tokenize(input_text)
                output_tokens = preprocessor.tokenize(output_text)
                
                pairs.append((input_tokens, output_tokens))
    
    logger.info(f"Created {len(pairs)} conversation pairs")
    
    return pairs


def filter_pairs(pairs: List[Tuple[List[str], List[str]]],
                min_length: int = 1,
                max_length: int = 20) -> List[Tuple[List[str], List[str]]]:
    """
    Filter pairs by length
    
    Args:
        pairs: List of (input, output) token pairs
        min_length: Minimum sequence length
        max_length: Maximum sequence length
        
    Returns:
        Filtered pairs
    """
    filtered = []
    
    for input_tokens, output_tokens in pairs:
        if (min_length <= len(input_tokens) <= max_length and
            min_length <= len(output_tokens) <= max_length):
            filtered.append((input_tokens, output_tokens))
    
    logger.info(f"Filtered pairs: {len(pairs)} -> {len(filtered)} "
               f"(kept {len(filtered)/len(pairs)*100:.1f}%)")
    
    return filtered


if __name__ == "__main__":
    # Test preprocessing
    from src.config import load_config
    from src.utils import logging as custom_logging
    from src.data.download import CornellCorpusDownloader
    
    custom_logging.setup_logging()
    config = load_config("config.yaml")
    
    # Get file paths
    downloader = CornellCorpusDownloader(
        config.data.corpus_url,
        config.data.raw_data_path
    )
    file_paths = downloader.get_file_paths()
    
    # Load data
    lines, conversations = load_cornell_data(file_paths)
    
    # Create preprocessor
    preprocessor = TextPreprocessor(lowercase=True)
    
    # Create pairs
    pairs = create_conversation_pairs(lines, conversations, preprocessor)
    
    # Filter pairs
    pairs = filter_pairs(pairs, 
                        min_length=config.data.min_length,
                        max_length=config.data.max_length)
    
    # Build vocabulary
    all_sentences = []
    for input_tokens, output_tokens in pairs:
        all_sentences.append(input_tokens)
        all_sentences.append(output_tokens)
    
    vocab = Vocabulary(
        pad_token=config.data.pad_token,
        sos_token=config.data.sos_token,
        eos_token=config.data.eos_token,
        unk_token=config.data.unk_token
    )
    
    vocab.build_from_sentences(
        all_sentences,
        max_size=config.data.vocab_size,
        min_freq=config.data.min_word_freq
    )
    
    # Save vocabulary
    vocab_path = Path(config.data.processed_path) / "vocab.pkl"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab.save(str(vocab_path))
    
    # Test encoding/decoding
    test_sentence = ["hello", "how", "are", "you", "?"]
    indices = vocab.encode(test_sentence, add_sos=True, add_eos=True)
    decoded = vocab.decode(indices)
    
    print(f"\nTest encoding/decoding:")
    print(f"Original: {test_sentence}")
    print(f"Indices: {indices}")
    print(f"Decoded: {decoded}")
    
    print(f"\n✅ Preprocessing complete!")
    print(f"  - Pairs: {len(pairs)}")
    print(f"  - Vocabulary: {len(vocab)} words")
