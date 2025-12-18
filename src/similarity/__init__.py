"""
Similarity computation modules
"""

from .tfidf import compute_tfidf_similarity
from .jaccard import compute_jaccard_similarity

__all__ = ['compute_tfidf_similarity', 'compute_jaccard_similarity']
