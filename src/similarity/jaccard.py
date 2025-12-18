"""
Jaccard similarity computation module
Token-based Jaccard similarity between papers and topics
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict, Set

from ..config import JACCARD_SIMILARITY_CSV
from ..utils import get_logger


class JaccardSimilarityComputer:
    """
    Computes token-based Jaccard similarity between papers and topics
    """
    
    def __init__(self):
        self.logger = get_logger()
    
    def tokenize(self, text: str) -> Set[str]:
        """
        Tokenize text into set of tokens
        
        Args:
            text: Input text (already preprocessed)
            
        Returns:
            Set of tokens
        """
        return set(text.lower().split())
    
    def jaccard_similarity(self, set1: Set[str], set2: Set[str]) -> float:
        """
        Compute Jaccard similarity between two sets
        
        Args:
            set1: First set
            set2: Second set
            
        Returns:
            Jaccard similarity score (0.0 to 1.0)
        """
        if not set1 and not set2:
            return 0.0
        
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def compute_similarities(
        self,
        paper_texts: Dict[str, str],
        topics: List[str],
        output_path: Path = JACCARD_SIMILARITY_CSV
    ) -> pd.DataFrame:
        """
        Compute Jaccard similarity between papers and topics
        
        Args:
            paper_texts: Dictionary mapping paper_id to preprocessed text
            topics: List of topics to compare against
            output_path: Path to save CSV output
            
        Returns:
            DataFrame with columns: paper_filename, topic, similarity_score
        """
        self.logger.info("Starting Jaccard similarity computation...")
        self.logger.info(f"Papers: {len(paper_texts)}, Topics: {len(topics)}")
        
        # Tokenize all papers
        self.logger.info("Tokenizing papers...")
        paper_tokens = {}
        for paper_id, text in paper_texts.items():
            paper_tokens[paper_id] = self.tokenize(text)
        
        # Tokenize all topics
        self.logger.info("Tokenizing topics...")
        topic_tokens = {}
        for topic in topics:
            topic_tokens[topic] = self.tokenize(topic)
        
        # Compute similarities
        self.logger.info("Computing Jaccard similarities...")
        results = []
        
        total_comparisons = len(paper_texts) * len(topics)
        completed = 0
        
        for paper_id, paper_set in paper_tokens.items():
            for topic, topic_set in topic_tokens.items():
                similarity_score = self.jaccard_similarity(paper_set, topic_set)
                
                results.append({
                    'paper_filename': paper_id,
                    'topic': topic,
                    'similarity_score': float(similarity_score)
                })
                
                completed += 1
                if completed % 10000 == 0:
                    self.logger.debug(f"Progress: {completed}/{total_comparisons} comparisons")
        
        df = pd.DataFrame(results)
        
        self.logger.info(f"Computed {len(df)} similarity scores")
        
        # Save to CSV
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        self.logger.info(f"Saved Jaccard similarities to {output_path}")
        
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


def compute_jaccard_similarity(
    paper_texts: Dict[str, str],
    topics: List[str],
    output_path: Path = JACCARD_SIMILARITY_CSV
) -> pd.DataFrame:
    """
    Convenience function to compute Jaccard similarity
    
    Args:
        paper_texts: Dictionary mapping paper_id to preprocessed text
        topics: List of topics
        output_path: Path to save CSV output
        
    Returns:
        DataFrame with similarity scores
    """
    computer = JaccardSimilarityComputer()
    return computer.compute_similarities(paper_texts, topics, output_path)
