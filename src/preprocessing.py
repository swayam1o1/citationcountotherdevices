"""
Text preprocessing module - cleans and tokenizes text for similarity computation
"""

import re
import string
from typing import List, Set
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

from .config import STOPWORDS_LANGUAGE
from .utils import get_logger


class TextPreprocessor:
    """
    Preprocesses text for similarity computation
    Handles lowercasing, stopword removal, and token cleanup
    """
    
    def __init__(self):
        self.logger = get_logger()
        self._ensure_nltk_data()
        
        try:
            self.stopwords: Set[str] = set(stopwords.words(STOPWORDS_LANGUAGE))
            self.logger.debug(f"Loaded {len(self.stopwords)} stopwords for {STOPWORDS_LANGUAGE}")
        except Exception as e:
            self.logger.warning(f"Failed to load stopwords: {e}. Using empty set.")
            self.stopwords = set()
    
    def _ensure_nltk_data(self):
        """Download required NLTK data if not present"""
        required_data = ['stopwords', 'punkt']
        
        for data_name in required_data:
            try:
                nltk.data.find(f'corpora/{data_name}' if data_name == 'stopwords' else f'tokenizers/{data_name}')
            except LookupError:
                self.logger.info(f"Downloading NLTK data: {data_name}")
                try:
                    nltk.download(data_name, quiet=True)
                except Exception as e:
                    self.logger.warning(f"Failed to download {data_name}: {e}")
    
    def clean_text(self, text: str) -> str:
        """
        Clean text - remove special characters, extra whitespace
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Strip
        text = text.strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        try:
            tokens = word_tokenize(text.lower())
        except Exception as e:
            self.logger.warning(f"NLTK tokenization failed: {e}. Using split().")
            tokens = text.lower().split()
        
        return tokens
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered token list
        """
        return [token for token in tokens if token not in self.stopwords]
    
    def remove_punctuation_and_numbers(self, tokens: List[str]) -> List[str]:
        """
        Remove punctuation and numeric-only tokens
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered token list
        """
        # Keep tokens that are not pure punctuation or pure numbers
        filtered = []
        for token in tokens:
            # Remove pure punctuation
            if all(c in string.punctuation for c in token):
                continue
            # Remove pure numbers
            if token.isdigit():
                continue
            # Keep mixed alphanumeric or alphabetic
            filtered.append(token)
        
        return filtered
    
    def preprocess(self, text: str, remove_stopwords: bool = True) -> List[str]:
        """
        Complete preprocessing pipeline
        
        Args:
            text: Input text
            remove_stopwords: Whether to remove stopwords
            
        Returns:
            List of preprocessed tokens
        """
        # Clean text
        text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove punctuation and numbers
        tokens = self.remove_punctuation_and_numbers(tokens)
        
        # Remove stopwords
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        
        # Remove empty tokens
        tokens = [t for t in tokens if t.strip()]
        
        return tokens
    
    def preprocess_to_string(self, text: str, remove_stopwords: bool = True) -> str:
        """
        Preprocess text and return as string
        
        Args:
            text: Input text
            remove_stopwords: Whether to remove stopwords
            
        Returns:
            Preprocessed text as string
        """
        tokens = self.preprocess(text, remove_stopwords)
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str], remove_stopwords: bool = True) -> List[str]:
        """
        Preprocess multiple texts
        
        Args:
            texts: List of input texts
            remove_stopwords: Whether to remove stopwords
            
        Returns:
            List of preprocessed texts (as strings)
        """
        self.logger.info(f"Preprocessing {len(texts)} texts...")
        
        results = []
        for text in texts:
            processed = self.preprocess_to_string(text, remove_stopwords)
            results.append(processed)
        
        self.logger.info("Preprocessing complete")
        return results
