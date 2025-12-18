"""
Data loading module - handles Excel citation data and paper file matching
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .config import (
    CITATIONS_FILE,
    RAW_PAPERS_DIR,
    CITATION_YEAR,
    CITATION_THRESHOLD,
    VALID_EXTENSIONS
)
from .utils import get_logger, validate_file_exists


class DataLoader:
    """Loads and filters citation data, matches papers with full-text files"""
    
    def __init__(self):
        self.logger = get_logger()
        self.citations_df: Optional[pd.DataFrame] = None
        self.filtered_papers: List[Dict] = []
        
    def load_citations(self) -> pd.DataFrame:
        """
        Load citation metadata from Excel file
        
        Returns:
            DataFrame with citation data
        """
        self.logger.info(f"Loading citation data from {CITATIONS_FILE}")
        
        if not validate_file_exists(CITATIONS_FILE):
            raise FileNotFoundError(f"Citations file not found: {CITATIONS_FILE}")
        
        try:
            self.citations_df = pd.read_excel(CITATIONS_FILE)
            self.logger.info(f"Loaded {len(self.citations_df)} papers from citations file")
            self.logger.info(f"Columns: {list(self.citations_df.columns)}")
            return self.citations_df
        except Exception as e:
            self.logger.error(f"Failed to load citations file: {e}")
            raise
    
    def filter_highly_cited_papers(self) -> pd.DataFrame:
        """
        Filter papers with citation count in CITATION_YEAR > CITATION_THRESHOLD
        
        Returns:
            Filtered DataFrame
        """
        if self.citations_df is None:
            raise ValueError("Citations data not loaded. Call load_citations() first.")
        
        self.logger.info(f"Filtering papers with {CITATION_YEAR} citations > {CITATION_THRESHOLD}")
        
        # Check if year column exists (try both int and string)
        year_col = CITATION_YEAR
        if year_col not in self.citations_df.columns:
            year_col = str(CITATION_YEAR)
        if year_col not in self.citations_df.columns:
            available_cols = list(self.citations_df.columns)
            self.logger.error(f"Column '{year_col}' not found. Available columns: {available_cols}")
            raise KeyError(f"Year column '{year_col}' not found in citations file")
        
        # Filter papers
        filtered_df = self.citations_df[self.citations_df[year_col] > CITATION_THRESHOLD].copy()
        
        self.logger.info(f"Found {len(filtered_df)} papers with {CITATION_YEAR} citations > {CITATION_THRESHOLD}")
        return filtered_df
    
    def find_paper_file(self, paper_identifier: str) -> Optional[Path]:
        """
        Find full-text file for a paper in RAW_PAPERS_DIR
        
        Args:
            paper_identifier: Paper identifier (filename without extension)
            
        Returns:
            Path to paper file if found, None otherwise
        """
        for ext in VALID_EXTENSIONS:
            # Try exact match
            filepath = RAW_PAPERS_DIR / f"{paper_identifier}{ext}"
            if filepath.exists():
                return filepath
            
            # Try case-insensitive match
            for file in RAW_PAPERS_DIR.glob(f"*{ext}"):
                if file.stem.lower() == paper_identifier.lower():
                    return file
        
        return None
    
    def match_papers_with_files(self, filtered_df: pd.DataFrame) -> List[Dict]:
        """
        Match filtered papers with their full-text files
        
        Args:
            filtered_df: Filtered DataFrame of highly-cited papers
            
        Returns:
            List of dictionaries with paper metadata and file paths
        """
        self.logger.info("Matching papers with full-text files...")
        
        matched_papers = []
        missing_papers = []
        
        for idx, row in filtered_df.iterrows():
            # Get paper identifier - try common column names
            paper_id = None
            for col_name in ['paper_id', 'filename', 'title', 'id', 'Paper', 'File', 'Filename']:
                if col_name in row.index:
                    paper_id = str(row[col_name])
                    break
            
            if paper_id is None:
                # Use first column as identifier
                paper_id = str(row.iloc[0])
            
            # Clean paper_id (remove extension if present)
            paper_id = Path(paper_id).stem
            
            # Find file
            paper_file = self.find_paper_file(paper_id)
            
            if paper_file is not None:
                # Use the year column (int or string)
                year_col = CITATION_YEAR if CITATION_YEAR in row.index else str(CITATION_YEAR)
                matched_papers.append({
                    'paper_id': paper_id,
                    'file_path': paper_file,
                    'citation_count': row[year_col],
                    'metadata': row.to_dict()
                })
                self.logger.debug(f"Matched: {paper_id} -> {paper_file}")
            else:
                missing_papers.append(paper_id)
                self.logger.warning(f"File not found for paper: {paper_id}")
        
        self.logger.info(f"Successfully matched {len(matched_papers)} papers")
        if missing_papers:
            self.logger.warning(f"Missing files for {len(missing_papers)} papers: {missing_papers[:10]}...")
        
        self.filtered_papers = matched_papers
        return matched_papers
    
    def get_all_paper_files(self) -> List[Path]:
        """
        Get all paper files from RAW_PAPERS_DIR for similarity computation
        
        Returns:
            List of Path objects for all valid paper files
        """
        self.logger.info(f"Scanning {RAW_PAPERS_DIR} for all paper files...")
        
        all_files = []
        for ext in VALID_EXTENSIONS:
            files = list(RAW_PAPERS_DIR.glob(f"*{ext}"))
            all_files.extend(files)
        
        self.logger.info(f"Found {len(all_files)} paper files in directory")
        return all_files
    
    def load_and_filter(self) -> Tuple[List[Dict], List[Path]]:
        """
        Complete data loading pipeline
        
        Returns:
            Tuple of (filtered papers with files, all paper files)
        """
        # Load citations
        self.load_citations()
        
        # Filter highly cited papers
        filtered_df = self.filter_highly_cited_papers()
        
        # Match with files
        matched_papers = self.match_papers_with_files(filtered_df)
        
        # Get all paper files for similarity computation
        all_files = self.get_all_paper_files()
        
        return matched_papers, all_files
