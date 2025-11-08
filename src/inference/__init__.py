"""
Inference package for seq2seq model.

Contains enhanced generation strategies:
- BeamSearchGenerator: Multi-path search for better quality
- TopKSampler: Diverse sampling from top-k tokens
"""

from src.inference.beam_search import BeamSearchGenerator, TopKSampler

__all__ = ['BeamSearchGenerator', 'TopKSampler']
