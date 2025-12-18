"""
TF-IDF similarity computation module
Uses scikit-learn for TF-IDF vectorization and cosine similarity
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from ..config import TFIDF_MAX_FEATURES, TFIDF_MIN_DF, TFIDF_MAX_DF, TFIDF_SIMILARITY_CSV
from ..utils import get_logger


class TfidfSimilarityComputer:
    """
    Computes TF-IDF based cosine similarity between papers and topics
    """
    
    def __init__(self):
        self.logger = get_logger()
        self.vectorizer = None
        self.tfidf_matrix = None
    
    def compute_similarities(
        self,
        paper_texts: Dict[str, str],
        topics: List[str],
        output_path: Path = TFIDF_SIMILARITY_CSV
    ) -> pd.DataFrame:
        """
        Compute TF-IDF cosine similarity between papers and topics
        
        Args:
            paper_texts: Dictionary mapping paper_id to preprocessed text
            topics: List of topics to compare against
            output_path: Path to save CSV output
            
        Returns:
            DataFrame with columns: paper_filename, topic, similarity_score
        """
        self.logger.info("Starting TF-IDF similarity computation...")
        self.logger.info(f"Papers: {len(paper_texts)}, Topics: {len(topics)}")
        
        # Prepare corpus: all paper texts + all topics
        paper_ids = list(paper_texts.keys())
        paper_texts_list = [paper_texts[pid] for pid in paper_ids]
        
        corpus = paper_texts_list + topics
        
        self.logger.info("Fitting TF-IDF vectorizer...")
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            min_df=TFIDF_MIN_DF,
            max_df=TFIDF_MAX_DF,
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Fit and transform corpus
        tfidf_matrix = self.vectorizer.fit_transform(corpus)
        
        # Split back into papers and topics
        paper_vectors = tfidf_matrix[:len(paper_ids)]
        topic_vectors = tfidf_matrix[len(paper_ids):]
        
        self.logger.info(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        self.logger.info(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        # Compute cosine similarity
        self.logger.info("Computing cosine similarities...")
        similarities = cosine_similarity(paper_vectors, topic_vectors)
        
        # Build results dataframe
        results = []
        for i, paper_id in enumerate(paper_ids):
            for j, topic in enumerate(topics):
                similarity_score = similarities[i, j]
                results.append({
                    'paper_filename': paper_id,
                    'topic': topic,
                    'similarity_score': float(similarity_score)
                })
        
        df = pd.DataFrame(results)
        
        self.logger.info(f"Computed {len(df)} similarity scores")
        
        # Save to CSV
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        self.logger.info(f"Saved TF-IDF similarities to {output_path}")
        
        return df
    
    def get_top_topics_for_paper(self, df: pd.DataFrame, paper_id: str, top_n: int = 10) -> pd.DataFrame:
        """
        Get top N topics for a specific paper
        
        Args:
            df: Results DataFrame
            paper_id: Paper identifier
            top_n: Number of top topics to return
            
        Returns:
            DataFrame with top topics sorted by similarity
        """
        paper_df = df[df['paper_filename'] == paper_id].copy()
        paper_df = paper_df.sort_values('similarity_score', ascending=False).head(top_n)
        return paper_df
    
    def get_top_papers_for_topic(self, df: pd.DataFrame, topic: str, top_n: int = 10) -> pd.DataFrame:
        """
        Get top N papers for a specific topic
        
        Args:
            df: Results DataFrame
            topic: Topic string
            top_n: Number of top papers to return
            
        Returns:
            DataFrame with top papers sorted by similarity
        """
        topic_df = df[df['topic'] == topic].copy()
        topic_df = topic_df.sort_values('similarity_score', ascending=False).head(top_n)
        return topic_df


def compute_tfidf_similarity(
    paper_texts: Dict[str, str],
    topics: List[str],
    output_path: Path = TFIDF_SIMILARITY_CSV
) -> pd.DataFrame:
    """
    Convenience function to compute TF-IDF similarity
    
    Args:
        paper_texts: Dictionary mapping paper_id to preprocessed text
        topics: List of topics
        output_path: Path to save CSV output
        
    Returns:
        DataFrame with similarity scores
    """
    computer = TfidfSimilarityComputer()
    return computer.compute_similarities(paper_texts, topics, output_path)
