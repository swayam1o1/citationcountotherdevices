"""
Text extraction module - extracts text from PDF and TXT files
"""

import PyPDF2
from pathlib import Path
from typing import Optional

from .utils import get_logger, validate_file_exists


class TextExtractor:
    """Extracts text from various file formats (PDF, TXT)"""
    
    def __init__(self):
        self.logger = get_logger()
    
    def extract_from_pdf(self, filepath: Path) -> Optional[str]:
        """
        Extract text from PDF file
        
        Args:
            filepath: Path to PDF file
            
        Returns:
            Extracted text or None if extraction fails
        """
        try:
            text_parts = []
            
            with open(filepath, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                num_pages = len(pdf_reader.pages)
                
                self.logger.debug(f"Extracting text from {num_pages} pages in {filepath.name}")
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            
            full_text = "\n\n".join(text_parts)
            
            if not full_text.strip():
                self.logger.warning(f"No text extracted from PDF: {filepath.name}")
                return None
            
            self.logger.info(f"Successfully extracted {len(full_text)} characters from {filepath.name}")
            return full_text
            
        except Exception as e:
            self.logger.error(f"Failed to extract text from PDF {filepath.name}: {e}")
            return None
    
    def extract_from_txt(self, filepath: Path) -> Optional[str]:
        """
        Extract text from TXT file
        
        Args:
            filepath: Path to TXT file
            
        Returns:
            Extracted text or None if extraction fails
        """
        try:
            # Try multiple encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    with open(filepath, 'r', encoding=encoding) as f:
                        text = f.read()
                    
                    if text.strip():
                        self.logger.info(f"Successfully extracted {len(text)} characters from {filepath.name} (encoding: {encoding})")
                        return text
                    
                except UnicodeDecodeError:
                    continue
            
            self.logger.warning(f"Failed to decode text file with any encoding: {filepath.name}")
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to extract text from TXT {filepath.name}: {e}")
            return None
    
    def extract_text(self, filepath: Path) -> Optional[str]:
        """
        Extract text from file (auto-detect format)
        
        Args:
            filepath: Path to file
            
        Returns:
            Extracted text or None if extraction fails
        """
        if not validate_file_exists(filepath):
            self.logger.error(f"File does not exist: {filepath}")
            return None
        
        extension = filepath.suffix.lower()
        
        if extension == '.pdf':
            return self.extract_from_pdf(filepath)
        elif extension == '.txt':
            return self.extract_from_txt(filepath)
        else:
            self.logger.warning(f"Unsupported file format: {extension} for {filepath.name}")
            return None
    
    def extract_batch(self, filepaths: list) -> dict:
        """
        Extract text from multiple files
        
        Args:
            filepaths: List of Path objects
            
        Returns:
            Dictionary mapping filename to extracted text
        """
        self.logger.info(f"Starting batch text extraction for {len(filepaths)} files...")
        
        results = {}
        successful = 0
        failed = 0
        
        for filepath in filepaths:
            text = self.extract_text(filepath)
            
            if text is not None:
                results[filepath.name] = text
                successful += 1
            else:
                failed += 1
        
        self.logger.info(f"Batch extraction complete: {successful} successful, {failed} failed")
        return results
