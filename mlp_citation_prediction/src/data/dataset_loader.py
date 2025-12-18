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
        feature_years: List[int] = None
    ):
        """
        Initialize the dataset loader.
        
        Args:
            excel_path: Path to 1992.xlsx file
            tfidf_path: Path to TF-IDF similarity CSV
            jaccard_path: Path to Jaccard similarity CSV
            target_year: Year to predict (default: 2022)
            feature_years: Years to use as features (default: [2019, 2020, 2021])
        """
        self.excel_path = Path(excel_path)
        self.tfidf_path = Path(tfidf_path)
        self.jaccard_path = Path(jaccard_path)
        self.target_year = target_year
        self.feature_years = feature_years or [2019, 2020, 2021]
        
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
        
        Returns:
            DataFrame with engineered features and target variable
        """
        logger.info("Engineering features...")
        
        # Extract article ID from filename (e.g., '9212088.txt' -> '9212088')
        self.tfidf_df['article_id'] = self.tfidf_df['paper_filename'].str.replace('.txt', '')
        self.jaccard_df['article_id'] = self.jaccard_df['paper_filename'].str.replace('.txt', '')
        
        # Convert Article Id to string for consistent merging
        self.citation_df['Article Id'] = self.citation_df['Article Id'].astype(str)
        
        # Create base feature dataframe with historical citations
        feature_columns = ['Article Id'] + self.feature_years + [self.target_year]
        available_years = [year for year in feature_columns if year in self.citation_df.columns or year == 'Article Id']
        
        self.feature_df = self.citation_df[available_years].copy()
        
        # Fill missing values with 0 for citation counts
        for year in self.feature_years:
            if year in self.feature_df.columns:
                self.feature_df[year] = self.feature_df[year].fillna(0)
        
        if self.target_year in self.feature_df.columns:
            self.feature_df[self.target_year] = self.feature_df[self.target_year].fillna(0)
        
        # Aggregate similarity features by paper
        logger.info("Aggregating TF-IDF features...")
        tfidf_agg = self.tfidf_df.groupby('article_id')['similarity_score'].agg([
            'mean', 'max', 'min', 'std', 'median'
        ]).reset_index()
        tfidf_agg.columns = ['Article Id', 'tfidf_mean', 'tfidf_max', 'tfidf_min', 
                             'tfidf_std', 'tfidf_median']
        
        logger.info("Aggregating Jaccard features...")
        jaccard_agg = self.jaccard_df.groupby('article_id')['similarity_score'].agg([
            'mean', 'max', 'min', 'std', 'median'
        ]).reset_index()
        jaccard_agg.columns = ['Article Id', 'jaccard_mean', 'jaccard_max', 'jaccard_min',
                               'jaccard_std', 'jaccard_median']
        
        # Merge similarity features
        self.feature_df = self.feature_df.merge(tfidf_agg, on='Article Id', how='left')
        self.feature_df = self.feature_df.merge(jaccard_agg, on='Article Id', how='left')
        
        # Fill missing similarity values with 0
        similarity_cols = [col for col in self.feature_df.columns if isinstance(col, str) and ('tfidf' in col or 'jaccard' in col)]
        self.feature_df[similarity_cols] = self.feature_df[similarity_cols].fillna(0)
        
        # Create temporal features
        logger.info("Creating temporal features...")
        
        # Citation growth rates
        if 2020 in self.feature_years and 2021 in self.feature_years:
            self.feature_df['citation_growth_2020_2021'] = (
                self.feature_df[2021] - self.feature_df[2020]
            )
        
        if 2019 in self.feature_years and 2020 in self.feature_years:
            self.feature_df['citation_growth_2019_2020'] = (
                self.feature_df[2020] - self.feature_df[2019]
            )
        
        # Cumulative citations
        if all(year in self.feature_df.columns for year in self.feature_years):
            self.feature_df['cumulative_citations'] = self.feature_df[self.feature_years].sum(axis=1)
            self.feature_df['avg_citations'] = self.feature_df[self.feature_years].mean(axis=1)
        
        # Citation trend (slope)
        if len(self.feature_years) >= 2:
            citation_matrix = self.feature_df[self.feature_years].values
            x = np.arange(len(self.feature_years))
            slopes = []
            for citations in citation_matrix:
                if len(citations) > 1:
                    slope = np.polyfit(x, citations, 1)[0]
                else:
                    slope = 0
                slopes.append(slope)
            self.feature_df['citation_trend'] = slopes
        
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
