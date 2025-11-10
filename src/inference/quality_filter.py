"""
Response Quality Filter

This module provides post-processing filters to detect and reject
low-quality generated responses, improving overall chatbot output quality.

Author: Chatbot-NLU-Cornell Team
Date: November 2025
"""

import re
from typing import List, Optional, Tuple


class ResponseQualityFilter:
    """
    Filters out low-quality responses based on various heuristics.

    This filter helps eliminate common issues in seq2seq chatbot responses:
    - Ultra-short or incomplete responses
    - Responses with grammar fragments
    - Responses that are only punctuation
    - Responses with leading/trailing issues
    """

    def __init__(
        self,
        min_content_words: int = 2,
        allow_single_word_responses: bool = True,
        filter_incomplete_sentences: bool = True,
        verbose: bool = False
    ):
        """
        Initialize the quality filter.

        Args:
            min_content_words: Minimum number of content words (non-punctuation)
            allow_single_word_responses: Allow responses like "yes", "no", "okay"
            filter_incomplete_sentences: Filter responses ending with "--", "..."
            verbose: Print filtering decisions
        """
        self.min_content_words = min_content_words
        self.allow_single_word_responses = allow_single_word_responses
        self.filter_incomplete_sentences = filter_incomplete_sentences
        self.verbose = verbose

        # Common punctuation tokens
        self.punctuation = {'.', ',', '?', '!', '...', '--', ';', ':', '"', "'"}

        # Acceptable single-word responses
        self.valid_single_words = {
            'yes', 'no', 'okay', 'ok', 'sure', 'thanks', 'hello', 'hi',
            'hey', 'bye', 'goodbye', 'please', 'sorry', 'right', 'wrong',
            'maybe', 'perhaps', 'never', 'always', 'exactly', 'indeed'
        }

        # Standalone pronouns that should be rejected
        self.standalone_pronouns = {'i', 'you', 'we', 'he', 'she', 'it', 'they'}

    def filter_response(self, tokens: List[str]) -> Tuple[bool, str]:
        """
        Check if a response should be filtered out.

        Args:
            tokens: List of token strings (lowercased)

        Returns:
            Tuple of (is_valid, reason)
            - is_valid: True if response passes all filters
            - reason: Explanation if filtered (empty string if valid)
        """
        if not tokens:
            return False, "Empty response"

        # Remove special tokens (SOS, EOS, PAD)
        cleaned_tokens = [
            t for t in tokens
            if t not in {'<sos>', '<eos>', '<pad>', '<unk>'}
        ]

        if not cleaned_tokens:
            return False, "Only special tokens"

        # Filter 1: Check content words (non-punctuation)
        content_words = [t for t in cleaned_tokens if t not in self.punctuation]

        if len(content_words) == 0:
            return False, "Only punctuation"

        # Filter 2: Minimum content words check
        if len(content_words) < self.min_content_words:
            # Exception: Allow valid single-word responses
            if len(content_words) == 1 and self.allow_single_word_responses:
                word = content_words[0].lower()
                if word in self.valid_single_words:
                    return True, ""

            return False, f"Too few content words ({len(content_words)} < {self.min_content_words})"

        # Filter 3: Reject standalone pronouns
        if len(content_words) == 1:
            word = content_words[0].lower()
            if word in self.standalone_pronouns:
                return False, f"Standalone pronoun: '{word}'"

        # Filter 4: Check for leading punctuation
        if cleaned_tokens[0] in {',', '.', '!', '?', '--', '...'}:
            return False, f"Starts with punctuation: '{cleaned_tokens[0]}'"

        # Filter 5: Check for incomplete sentences (if enabled)
        if self.filter_incomplete_sentences:
            text = ' '.join(cleaned_tokens)

            # Ends with "--" (incomplete thought)
            if text.endswith('--') or ' -- ' in text:
                # Allow if there's substantial content before the "--"
                if len(content_words) < 4:
                    return False, "Incomplete sentence ending with '--'"

            # Multiple consecutive punctuation marks
            if re.search(r'[.!?,]{3,}', text):
                return False, "Excessive punctuation"

        # Filter 6: Check for fragmented responses (very short with punctuation issues)
        if len(content_words) <= 3:
            text = ' '.join(cleaned_tokens)

            # Patterns like "a button ." or "from the ."
            if re.match(r'^(a|an|the)\s+\w+\s*[.,!?]$', text):
                return False, "Fragmented response (article + noun)"

            # Patterns like "we ." or "they ."
            if re.match(r'^\w+\s*[.,!?]$', text) and content_words[0] in self.standalone_pronouns:
                return False, "Single pronoun with punctuation"

        # Filter 7: Check for nonsensical patterns
        text = ' '.join(cleaned_tokens).lower()

        # Repeated words (e.g., "? ? ?")
        words_only = [w for w in content_words if w not in self.punctuation]
        if len(words_only) >= 2 and len(set(words_only)) == 1:
            return False, "Repeated word pattern"

        # All filters passed
        return True, ""

    def get_fallback_response(self, filter_reason: str) -> List[str]:
        """
        Get a fallback response when the generated response is filtered.

        Args:
            filter_reason: Reason why the response was filtered

        Returns:
            List of tokens for fallback response
        """
        # Different fallbacks based on filter reason
        if "Too few" in filter_reason or "Empty" in filter_reason:
            return ["sorry", ",", "what", "?"]
        elif "punctuation" in filter_reason:
            return ["sorry", ",", "i", "didnt", "understand", "."]
        elif "incomplete" in filter_reason or "--" in filter_reason:
            return ["hmm", "...", "let", "me", "think", "."]
        elif "pronoun" in filter_reason:
            return ["yes", "?"]
        else:
            # Generic fallback
            return ["sorry", ",", "could", "you", "repeat", "?"]

    def process_response(self, tokens: List[str], use_fallback: bool = True) -> Tuple[List[str], bool]:
        """
        Process a response, filtering and optionally replacing with fallback.

        Args:
            tokens: Generated response tokens
            use_fallback: Replace filtered responses with fallback

        Returns:
            Tuple of (final_tokens, was_filtered)
            - final_tokens: Original tokens if valid, fallback if filtered
            - was_filtered: True if response was filtered
        """
        is_valid, reason = self.filter_response(tokens)

        if is_valid:
            return tokens, False
        else:
            if self.verbose:
                print(f"[FILTER] Rejected: {' '.join(tokens[:10])} ... Reason: {reason}")

            if use_fallback:
                fallback = self.get_fallback_response(reason)
                if self.verbose:
                    print(f"[FILTER] Fallback: {' '.join(fallback)}")
                return fallback, True
            else:
                return tokens, True


def create_quality_filter(
    min_content_words: int = 2,
    allow_single_word: bool = True,
    filter_incomplete: bool = True,
    verbose: bool = False
) -> ResponseQualityFilter:
    """
    Factory function to create a quality filter with default settings.

    Args:
        min_content_words: Minimum number of content words required
        allow_single_word: Allow valid single-word responses (yes, no, etc.)
        filter_incomplete: Filter incomplete sentences
        verbose: Print filtering decisions

    Returns:
        ResponseQualityFilter instance
    """
    return ResponseQualityFilter(
        min_content_words=min_content_words,
        allow_single_word_responses=allow_single_word,
        filter_incomplete_sentences=filter_incomplete,
        verbose=verbose
    )


# Example usage
if __name__ == "__main__":
    # Create filter
    filter = create_quality_filter(verbose=True)

    # Test cases
    test_cases = [
        ["hi", "."],                          # Valid single word
        ["i", "."],                           # Invalid - standalone pronoun
        ["a", "button", "."],                 # Invalid - article + noun
        ["we", "went", "to", "--"],          # Invalid - incomplete
        ["okay", "."],                        # Valid single word
        ["im", "fine", "thanks"],            # Valid
        ["what", ",", "let", "me", "here"],  # Valid (enough content)
        [",", "father", "..."],              # Invalid - starts with punctuation
        [".", ".", "."],                      # Invalid - only punctuation
        ["yes", "?"],                         # Valid
        ["how", "are", "you", "?"],          # Valid
    ]

    print("Testing Quality Filter:")
    print("=" * 60)

    for tokens in test_cases:
        processed, was_filtered = filter.process_response(tokens)
        status = "FILTERED" if was_filtered else "VALID"
        print(f"\n[{status}] Input: {' '.join(tokens)}")
        if was_filtered:
            print(f"         Output: {' '.join(processed)}")

    print("\n" + "=" * 60)
