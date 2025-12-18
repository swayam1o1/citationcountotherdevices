"""
Main pipeline orchestrator
Executes the complete workflow: filter → extract topics → consolidate → compute similarities
"""

import sys
from pathlib import Path

from src.config import (
    ensure_directories,
    TRENDING_TOPICS_PER_PAPER,
    TRENDING_TOPICS_GLOBAL,
    TFIDF_SIMILARITY_CSV,
    JACCARD_SIMILARITY_CSV
)
from src.utils import (
    setup_logging,
    get_logger,
    save_json,
    consolidate_topics
)
from src.data_loader import DataLoader
from src.text_extraction import TextExtractor
from src.topic_extraction import TopicExtractor
from src.preprocessing import TextPreprocessor
from src.similarity.tfidf import compute_tfidf_similarity
from src.similarity.jaccard import compute_jaccard_similarity


def main():
    """
    Main pipeline execution
    """
    # Setup
    ensure_directories()
    setup_logging()
    logger = get_logger()
    
    logger.info("=" * 80)
    logger.info("CITATION COUNT TOPIC ANALYSIS PIPELINE")
    logger.info("=" * 80)
    
    try:
        # ==========================================
        # STEP 1: FILTER PAPERS
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: FILTERING HIGHLY-CITED PAPERS")
        logger.info("=" * 80)
        
        data_loader = DataLoader()
        filtered_papers, all_paper_files = data_loader.load_and_filter()
        
        if not filtered_papers:
            logger.error("No papers matched criteria. Exiting.")
            sys.exit(1)
        
        logger.info(f"Selected {len(filtered_papers)} highly-cited papers for topic extraction")
        logger.info(f"Found {len(all_paper_files)} total papers for similarity computation")
        
        # ==========================================
        # STEP 2: EXTRACT TEXT FROM PAPERS
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: EXTRACTING TEXT FROM PAPERS")
        logger.info("=" * 80)
        
        text_extractor = TextExtractor()
        
        # Extract text from highly-cited papers
        logger.info("Extracting text from highly-cited papers...")
        papers_with_text = []
        for paper in filtered_papers:
            text = text_extractor.extract_text(paper['file_path'])
            if text:
                papers_with_text.append({
                    'paper_id': paper['paper_id'],
                    'text': text,
                    'file_path': paper['file_path']
                })
            else:
                logger.warning(f"Skipping paper {paper['paper_id']} - text extraction failed")
        
        if not papers_with_text:
            logger.error("No papers with extractable text. Exiting.")
            sys.exit(1)
        
        logger.info(f"Successfully extracted text from {len(papers_with_text)} papers")
        
        # ==========================================
        # STEP 3: TOPIC EXTRACTION
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: EXTRACTING TOPICS FROM PAPERS")
        logger.info("=" * 80)
        
        topic_extractor = TopicExtractor()
        topics_per_paper = topic_extractor.extract_batch(papers_with_text)
        
        if not topics_per_paper:
            logger.error("No topics extracted. Exiting.")
            sys.exit(1)
        
        logger.info(f"Successfully extracted topics from {len(topics_per_paper)} papers")
        
        # Save per-paper topics
        save_json(topics_per_paper, TRENDING_TOPICS_PER_PAPER)
        
        # ==========================================
        # STEP 4: CONSOLIDATE TOPICS
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: CONSOLIDATING TOPICS")
        logger.info("=" * 80)
        
        global_topics = consolidate_topics(topics_per_paper)
        
        # Save global topics
        save_json({'topics': global_topics}, TRENDING_TOPICS_GLOBAL)
        logger.info(f"Saved {len(global_topics)} unique topics to {TRENDING_TOPICS_GLOBAL}")
        
        # ==========================================
        # STEP 5: EXTRACT TEXT FROM ALL PAPERS
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: EXTRACTING TEXT FROM ALL PAPERS")
        logger.info("=" * 80)
        
        logger.info(f"Extracting text from {len(all_paper_files)} papers...")
        all_papers_text = {}
        for paper_file in all_paper_files:
            text = text_extractor.extract_text(paper_file)
            if text:
                all_papers_text[paper_file.name] = text
            else:
                logger.debug(f"Skipping {paper_file.name} - text extraction failed")
        
        logger.info(f"Successfully extracted text from {len(all_papers_text)} papers")
        
        # ==========================================
        # STEP 6: PREPROCESS TEXTS
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 6: PREPROCESSING TEXTS")
        logger.info("=" * 80)
        
        preprocessor = TextPreprocessor()
        
        logger.info("Preprocessing paper texts...")
        preprocessed_papers = {}
        for paper_id, text in all_papers_text.items():
            preprocessed_text = preprocessor.preprocess_to_string(text, remove_stopwords=True)
            preprocessed_papers[paper_id] = preprocessed_text
        
        logger.info(f"Preprocessed {len(preprocessed_papers)} papers")
        
        # ==========================================
        # STEP 7: COMPUTE TF-IDF SIMILARITY
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 7: COMPUTING TF-IDF SIMILARITY")
        logger.info("=" * 80)
        
        tfidf_df = compute_tfidf_similarity(
            paper_texts=preprocessed_papers,
            topics=global_topics,
            output_path=TFIDF_SIMILARITY_CSV
        )
        
        logger.info(f"TF-IDF similarity computation complete: {len(tfidf_df)} scores")
        
        # ==========================================
        # STEP 8: COMPUTE JACCARD SIMILARITY
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("STEP 8: COMPUTING JACCARD SIMILARITY")
        logger.info("=" * 80)
        
        jaccard_df = compute_jaccard_similarity(
            paper_texts=preprocessed_papers,
            topics=global_topics,
            output_path=JACCARD_SIMILARITY_CSV
        )
        
        logger.info(f"Jaccard similarity computation complete: {len(jaccard_df)} scores")
        
        # ==========================================
        # PIPELINE COMPLETE
        # ==========================================
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE EXECUTION COMPLETE")
        logger.info("=" * 80)
        
        logger.info("\nOutput files generated:")
        logger.info(f"  1. Topics per paper: {TRENDING_TOPICS_PER_PAPER}")
        logger.info(f"  2. Global topics: {TRENDING_TOPICS_GLOBAL}")
        logger.info(f"  3. TF-IDF similarities: {TFIDF_SIMILARITY_CSV}")
        logger.info(f"  4. Jaccard similarities: {JACCARD_SIMILARITY_CSV}")
        
        logger.info("\nStatistics:")
        logger.info(f"  - Highly-cited papers analyzed: {len(topics_per_paper)}")
        logger.info(f"  - Unique topics extracted: {len(global_topics)}")
        logger.info(f"  - Total papers for similarity: {len(preprocessed_papers)}")
        logger.info(f"  - Total similarity scores: {len(tfidf_df)}")
        
        logger.info("\n" + "=" * 80)
        logger.info("SUCCESS: All pipeline steps completed successfully!")
        logger.info("=" * 80)
        
    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\nPipeline failed with error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
