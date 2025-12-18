"""
Configuration Template
Copy values from this template to src/config.py to customize the pipeline
"""

# ============================================================================
# DATA PATHS - UPDATE THESE TO MATCH YOUR SETUP
# ============================================================================

# Directory containing paper files (PDF or TXT)
RAW_PAPERS_DIR = "/Users/swayam/Downloads/1992"

# Excel file with citation metadata
CITATIONS_FILE = "/Users/swayam/Downloads/1992.xlsx"

# ============================================================================
# CITATION FILTERING
# ============================================================================

# Year column to use for filtering
CITATION_YEAR = 2021

# Minimum citation count threshold (papers with > this value are selected)
CITATION_THRESHOLD = 20

# ============================================================================
# TOPIC EXTRACTION
# ============================================================================

# Number of topics to extract per paper (MUST be exactly 5 per requirements)
TOPICS_PER_PAPER = 5

# Topic word count constraints
MIN_TOPIC_WORDS = 2
MAX_TOPIC_WORDS = 6

# Maximum retry attempts for LLaMA extraction
MAX_RETRY_ATTEMPTS = 3

# ============================================================================
# LLAMA CONFIGURATION
# ============================================================================

# LLaMA model name (must be available in Ollama)
LLAMA_MODEL = "llama-3.2-3b-instruct"

# Ollama API endpoint (local by default)
LLAMA_API_URL = "http://localhost:11434/api/generate"

# Temperature for LLaMA (0.0-1.0, lower = more consistent)
LLAMA_TEMPERATURE = 0.3

# Maximum tokens for LLaMA response
LLAMA_MAX_TOKENS = 200

# ============================================================================
# TEXT PREPROCESSING
# ============================================================================

# Language for stopword removal
STOPWORDS_LANGUAGE = "english"

# ============================================================================
# TF-IDF SIMILARITY
# ============================================================================

# Maximum features for TF-IDF vectorizer
TFIDF_MAX_FEATURES = 10000

# Minimum document frequency (ignore terms in fewer docs)
TFIDF_MIN_DF = 1

# Maximum document frequency (ignore terms in more than this % of docs)
TFIDF_MAX_DF = 0.95

# ============================================================================
# FILE PROCESSING
# ============================================================================

# Valid file extensions to process
VALID_EXTENSIONS = ['.pdf', '.txt']

# ============================================================================
# EXAMPLE CONFIGURATIONS FOR DIFFERENT SCENARIOS
# ============================================================================

"""
SCENARIO 1: STRICTER CITATION FILTER
Use for highly influential papers only:
  CITATION_THRESHOLD = 50

SCENARIO 2: MORE LENIENT CITATION FILTER
Use for broader analysis:
  CITATION_THRESHOLD = 10

SCENARIO 3: DIFFERENT YEAR
Analyze citation impact in different year:
  CITATION_YEAR = 2020

SCENARIO 4: MORE AGGRESSIVE RETRY
For unreliable LLaMA connection:
  MAX_RETRY_ATTEMPTS = 5

SCENARIO 5: REMOTE LLAMA API
If using hosted LLaMA:
  LLAMA_API_URL = "https://your-api.com/generate"
  # May need to adjust TopicExtractor._call_llama() for auth

SCENARIO 6: LARGER TF-IDF VOCABULARY
For very large corpus:
  TFIDF_MAX_FEATURES = 50000

SCENARIO 7: FILTER COMMON TERMS
To ignore very common terms:
  TFIDF_MIN_DF = 5  # Ignore terms in < 5 docs
  TFIDF_MAX_DF = 0.7  # Ignore terms in > 70% of docs
"""

# ============================================================================
# ADVANCED: CUSTOM LLAMA PROMPT TEMPLATE
# ============================================================================

"""
To customize the LLaMA prompt, edit TopicExtractor._build_prompt() in:
  src/topic_extraction.py

Example modifications:
- Add domain-specific instructions
- Provide example topics (but avoid biasing results)
- Adjust strictness of constraints
"""

# ============================================================================
# ADVANCED: BATCH PROCESSING
# ============================================================================

"""
For very large datasets, implement batch processing in main.py:

BATCH_SIZE = 50

# Process papers in batches
for i in range(0, len(papers), BATCH_SIZE):
    batch = papers[i:i+BATCH_SIZE]
    results = process_batch(batch)
    save_intermediate_results(results, batch_num=i//BATCH_SIZE)
"""

# ============================================================================
# ADVANCED: PARALLEL PROCESSING
# ============================================================================

"""
Speed up text extraction with multiprocessing:

from multiprocessing import Pool

def extract_text_parallel(filepaths, num_workers=4):
    with Pool(num_workers) as pool:
        results = pool.map(text_extractor.extract_text, filepaths)
    return results
"""
