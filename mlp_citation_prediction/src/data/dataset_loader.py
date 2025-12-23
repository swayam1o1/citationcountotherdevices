"""
Dataset loading and preprocessing for citation count prediction.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import logging

logger = logging.getLogger(__name__)


class CitationDatasetLoader:
    """Load and prepare citation data with similarity features."""
    
    def __init__(
        self,
        excel_path: str,
        tfidf_path: str,
        jaccard_path: str,
        target_year: int = 2022,
        feature_years: List[int] = None,
        use_overall_similarity: bool = False
    ):
        """
        Initialize the dataset loader.
        
        Args:
            excel_path: Path to 1992.xlsx file
            tfidf_path: Path to TF-IDF similarity CSV (per-topic or overall)
            jaccard_path: Path to Jaccard similarity CSV (per-topic or overall)
            target_year: Year to predict (default: 2022)
            feature_years: Years to use as features (default: [2019, 2020, 2021])
            use_overall_similarity: If True, expects single similarity score per paper
        """
        self.excel_path = Path(excel_path)
        self.tfidf_path = Path(tfidf_path)
        self.jaccard_path = Path(jaccard_path)
        self.target_year = target_year
        self.feature_years = feature_years or [2019, 2020, 2021]
        self.use_overall_similarity = use_overall_similarity
        
        self.citation_df = None
        self.tfidf_df = None
        self.jaccard_df = None
        self.feature_df = None
        
    def load_data(self):
        """Load all data sources."""
        logger.info("Loading citation data from Excel...")
        self.citation_df = pd.read_excel(self.excel_path)
        logger.info(f"Loaded {len(self.citation_df)} papers")
        
        logger.info("Loading TF-IDF similarity data...")
        self.tfidf_df = pd.read_csv(self.tfidf_path)
        logger.info(f"Loaded {len(self.tfidf_df)} TF-IDF similarity records")
        
        logger.info("Loading Jaccard similarity data...")
        self.jaccard_df = pd.read_csv(self.jaccard_path)
        logger.info(f"Loaded {len(self.jaccard_df)} Jaccard similarity records")
        
    def engineer_features(self) -> pd.DataFrame:
        """
        Engineer features from citation history and similarity metrics.
        Uses RAW similarity scores per topic (no aggregation).
        
        Returns:
            DataFrame with engineered features and target variable
        """
        logger.info("Engineering features...")
        
        # Extract article ID from filename (e.g., '9212088.txt' -> '9212088')
        self.tfidf_df['article_id'] = self.tfidf_df['paper_filename'].str.replace('.txt', '')
        self.jaccard_df['article_id'] = self.jaccard_df['paper_filename'].str.replace('.txt', '')
        
        # Convert Article Id to string for consistent merging
        self.citation_df['Article Id'] = self.citation_df['Article Id'].astype(str)
        
        # Create base feature dataframe with historical citations (ONLY 2021)
        feature_columns = ['Article Id'] + self.feature_years + [self.target_year]
        available_years = [year for year in feature_columns if year in self.citation_df.columns or year == 'Article Id']
        
        self.feature_df = self.citation_df[available_years].copy()
        
        # Fill missing values with 0 for citation counts
        for year in self.feature_years:
            if year in self.feature_df.columns:
                self.feature_df[year] = self.feature_df[year].fillna(0)
        
        if self.target_year in self.feature_df.columns:
            self.feature_df[self.target_year] = self.feature_df[self.target_year].fillna(0)
        
        if self.use_overall_similarity:
            # Use overall similarity (one score per paper)
            logger.info("Using overall similarity scores...")
            tfidf_overall = self.tfidf_df[['article_id', 'similarity_score']].copy()
            tfidf_overall.columns = ['Article Id', 'tfidf_similarity']
            
            jaccard_overall = self.jaccard_df[['article_id', 'similarity_score']].copy()
            jaccard_overall.columns = ['Article Id', 'jaccard_similarity']
            
            # Merge overall similarity features
            self.feature_df = self.feature_df.merge(tfidf_overall, on='Article Id', how='left')
            self.feature_df = self.feature_df.merge(jaccard_overall, on='Article Id', how='left')
        else:
            # Pivot TF-IDF to get raw similarity per topic (NO AGGREGATION)
            logger.info("Pivoting TF-IDF similarities (raw per topic)...")
            tfidf_pivot = self.tfidf_df.pivot(
                index='article_id',
                columns='topic',
                values='similarity_score'
            ).reset_index()
            tfidf_pivot.columns = ['Article Id'] + [f'tfidf_{col}' for col in tfidf_pivot.columns[1:]]
            
            # Pivot Jaccard to get raw similarity per topic (NO AGGREGATION)
            logger.info("Pivoting Jaccard similarities (raw per topic)...")
            jaccard_pivot = self.jaccard_df.pivot(
                index='article_id',
                columns='topic',
                values='similarity_score'
            ).reset_index()
            jaccard_pivot.columns = ['Article Id'] + [f'jaccard_{col}' for col in jaccard_pivot.columns[1:]]
            
            # Merge raw similarity features
            self.feature_df = self.feature_df.merge(tfidf_pivot, on='Article Id', how='left')
            self.feature_df = self.feature_df.merge(jaccard_pivot, on='Article Id', how='left')
        
        # Fill missing similarity values with 0
        similarity_cols = [col for col in self.feature_df.columns if isinstance(col, str) and ('tfidf_' in col or 'jaccard_' in col)]
        self.feature_df[similarity_cols] = self.feature_df[similarity_cols].fillna(0)
        
        # Convert all column names to strings (required by scikit-learn)
        self.feature_df.columns = self.feature_df.columns.astype(str)
        
        logger.info(f"Created feature dataframe with shape: {self.feature_df.shape}")
        logger.info(f"Feature columns: {self.feature_df.columns.tolist()}")
        
        return self.feature_df
    
    def prepare_data(
        self,
        drop_zeros: bool = False
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features (X) and target (y) for modeling.
        
        Args:
            drop_zeros: Whether to drop papers with 0 citations in 2022
        
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if self.feature_df is None:
            raise ValueError("Must call engineer_features() first")
        
        # Remove rows where target is missing (use string version of target year)
        target_col = str(self.target_year)
        valid_data = self.feature_df[self.feature_df[target_col].notna()].copy()
        
        if drop_zeros:
            valid_data = valid_data[valid_data[target_col] > 0]
            logger.info(f"Dropped papers with 0 citations in {self.target_year}")
        
        # Separate features and target (use string version of target year)
        feature_cols = [col for col in valid_data.columns 
                       if col not in ['Article Id', str(self.target_year)]]
        
        X = valid_data[feature_cols]
        y = valid_data[target_col]
        
        logger.info(f"Prepared data: X shape {X.shape}, y shape {y.shape}")
        logger.info(f"Target statistics - Mean: {y.mean():.2f}, "
                   f"Std: {y.std():.2f}, Min: {y.min():.2f}, Max: {y.max():.2f}")
        
        return X, y
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature column names."""
        if self.feature_df is None:
            return []
        return [col for col in self.feature_df.columns 
                if col not in ['Article Id', str(self.target_year)]]
