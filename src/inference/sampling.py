"""
Advanced sampling strategies for text generation.

This module provides better decoding methods than greedy search:
- Nucleus (top-p) sampling: Samples from top probability mass
- Top-k sampling: Samples from top-k tokens
- Temperature scaling: Controls randomness
"""

import torch
import torch.nn.functional as F
from typing import Optional


def nucleus_sampling(
    logits: torch.Tensor,
    p: float = 0.9,
    temperature: float = 1.0,
    top_k: Optional[int] = None
) -> torch.Tensor:
    """
    Nucleus (top-p) sampling for text generation.
    
    Instead of always picking the highest probability token (greedy),
    this samples from the smallest set of tokens whose cumulative
    probability exceeds p.
    
    Args:
        logits: Raw model outputs [batch_size, vocab_size]
        p: Cumulative probability threshold (0.0 to 1.0)
           - p=1.0: Sample from all tokens
           - p=0.9: Sample from top 90% probability mass
           - p=0.5: Sample from top 50% probability mass
        temperature: Controls randomness
           - temperature=1.0: Normal
           - temperature>1.0: More random
           - temperature<1.0: More deterministic
        top_k: Optional - only consider top-k tokens before nucleus
    
    Returns:
        Sampled token indices [batch_size]
    
    Example:
        >>> logits = model.decode_step(...)  # [1, 10004]
        >>> next_token = nucleus_sampling(logits, p=0.9, temperature=0.8)
        >>> # More diverse than greedy, less random than pure sampling
    """
    # Apply temperature scaling
    logits = logits / temperature
    
    # Optional: Apply top-k filtering first
    if top_k is not None:
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = -float('Inf')
    
    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    
    # Calculate cumulative probabilities
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # Remove tokens with cumulative probability above threshold
    sorted_indices_to_remove = cumulative_probs > p
    
    # Keep at least one token (the highest probability one)
    sorted_indices_to_remove[..., 0] = False
    
    # Scatter back to original indexing
    indices_to_remove = sorted_indices_to_remove.scatter(
        -1, sorted_indices, sorted_indices_to_remove
    )
    
    # Set removed tokens to -inf
    logits[indices_to_remove] = -float('Inf')
    
    # Sample from the filtered distribution
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
    
    return next_token


def top_k_sampling(
    logits: torch.Tensor,
    k: int = 50,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Top-k sampling - sample from top-k most likely tokens.
    
    Args:
        logits: Raw model outputs [batch_size, vocab_size]
        k: Number of top tokens to consider
        temperature: Controls randomness
    
    Returns:
        Sampled token indices [batch_size]
    """
    # Apply temperature
    logits = logits / temperature
    
    # Get top-k logits
    top_k_logits, top_k_indices = torch.topk(logits, k, dim=-1)
    
    # Sample from top-k
    probs = F.softmax(top_k_logits, dim=-1)
    selected = torch.multinomial(probs, num_samples=1)
    
    # Map back to vocabulary indices
    next_token = top_k_indices.gather(-1, selected).squeeze(-1)
    
    return next_token


def temperature_sampling(
    logits: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Sample with temperature scaling.
    
    Args:
        logits: Raw model outputs [batch_size, vocab_size]
        temperature: Controls randomness
           - Low (0.5): More focused/conservative
           - Medium (1.0): Balanced
           - High (1.5): More creative/random
    
    Returns:
        Sampled token indices [batch_size]
    """
    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return next_token


def repetition_penalty_logits(
    logits: torch.Tensor,
    generated_tokens: list,
    penalty: float = 1.2,
    window: int = 5
) -> torch.Tensor:
    """
    Apply repetition penalty to logits.
    
    Penalizes tokens that were recently generated to prevent
    repetitive outputs like "i you . i you . i you ."
    
    Args:
        logits: Raw model outputs [batch_size, vocab_size]
        generated_tokens: List of previously generated token IDs
        penalty: Penalty multiplier (>1.0 to discourage repetition)
        window: Look back this many tokens
    
    Returns:
        Modified logits with repetition penalty applied
    """
    if len(generated_tokens) == 0:
        return logits
    
    # Get recent tokens (within window)
    recent_tokens = generated_tokens[-window:]
    
    # Apply penalty to recently used tokens
    for token_id in recent_tokens:
        if token_id < logits.size(-1):  # Valid token
            logits[..., token_id] = logits[..., token_id] / penalty
    
    return logits


def combined_sampling(
    logits: torch.Tensor,
    generated_tokens: list,
    method: str = 'nucleus',
    p: float = 0.9,
    k: int = 50,
    temperature: float = 0.8,
    repetition_penalty: float = 1.2,
    repetition_window: int = 5
) -> torch.Tensor:
    """
    Combined sampling with repetition penalty.
    
    This is the recommended function to use - combines multiple
    techniques for best results.
    
    Args:
        logits: Raw model outputs [batch_size, vocab_size]
        generated_tokens: Previously generated tokens
        method: 'nucleus', 'top_k', or 'temperature'
        p: Nucleus sampling threshold
        k: Top-k value
        temperature: Temperature scaling
        repetition_penalty: Penalty for repeated tokens
        repetition_window: How far back to look for repetitions
    
    Returns:
        Sampled token indices [batch_size]
    
    Example:
        >>> generated = []
        >>> for step in range(max_length):
        ...     logits = model.decode_step(...)
        ...     token = combined_sampling(logits, generated, method='nucleus')
        ...     generated.append(token.item())
    """
    # Apply repetition penalty
    logits = repetition_penalty_logits(
        logits, generated_tokens,
        penalty=repetition_penalty,
        window=repetition_window
    )
    
    # Sample using chosen method
    if method == 'nucleus':
        return nucleus_sampling(logits, p=p, temperature=temperature)
    elif method == 'top_k':
        return top_k_sampling(logits, k=k, temperature=temperature)
    elif method == 'temperature':
        return temperature_sampling(logits, temperature=temperature)
    else:
        # Fallback to greedy
        return logits.argmax(dim=-1)


# Recommended presets
PRESETS = {
    'creative': {
        'method': 'nucleus',
        'p': 0.95,
        'temperature': 1.0,
        'repetition_penalty': 1.3
    },
    'balanced': {
        'method': 'nucleus',
        'p': 0.9,
        'temperature': 0.8,
        'repetition_penalty': 1.2
    },
    'conservative': {
        'method': 'nucleus',
        'p': 0.7,
        'temperature': 0.6,
        'repetition_penalty': 1.5
    },
    'diverse': {
        'method': 'top_k',
        'k': 50,
        'temperature': 1.2,
        'repetition_penalty': 1.5
    }
}


def sample_with_preset(
    logits: torch.Tensor,
    generated_tokens: list,
    preset: str = 'balanced'
) -> torch.Tensor:
    """
    Sample using a preset configuration.
    
    Args:
        logits: Raw model outputs
        generated_tokens: Previously generated tokens
        preset: 'creative', 'balanced', 'conservative', or 'diverse'
    
    Returns:
        Sampled token
    """
    if preset not in PRESETS:
        preset = 'balanced'
    
    return combined_sampling(logits, generated_tokens, **PRESETS[preset])
