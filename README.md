# Citation Count Topic Analysis Pipeline

## 📋 Overview

Production-grade Python system for extracting trending technical/physics topics from highly-cited academic papers and computing similarity scores across entire paper corpus.

## 🎯 Features

- **Automated Paper Filtering**: Filters papers based on citation count thresholds
- **Multi-Format Support**: Handles both PDF and TXT paper formats
- **LLaMA 3.2 Integration**: Extracts exactly 5 technical topics per paper with validation
- **Dual Similarity Metrics**: Computes TF-IDF and Jaccard similarities
- **Production-Grade**: Comprehensive logging, error handling, and modular architecture

## 📁 Project Structure

```
citation-count/
│
├── data/
│   ├── raw_papers/          # Internal cache (optional)
│   └── citations.xlsx       # Symbolic link
│
├── src/
│   ├── __init__.py
│   ├── config.py            # Configuration & paths
│   ├── data_loader.py       # Excel & file matching
│   ├── text_extraction.py   # PDF/TXT extraction
│   ├── topic_extraction.py  # LLaMA integration
│   ├── preprocessing.py     # Text cleaning
│   ├── similarity/
│   │   ├── __init__.py
│   │   ├── tfidf.py        # TF-IDF similarity
│   │   └── jaccard.py      # Jaccard similarity
│   └── utils.py            # Logging & helpers
│
├── outputs/
│   ├── trending_topics_per_paper.json
│   ├── trending_topics_global.json
│   ├── tfidf_similarity.csv
│   └── jaccard_similarity.csv
│
├── logs/
│   └── pipeline.log
│
├── main.py                 # Pipeline orchestrator
├── requirements.txt
└── README.md
```

## 🚀 Installation

### 1. Prerequisites

- Python 3.8+
- Ollama (for local LLaMA 3.2 inference)

### 2. Install Ollama and LLaMA 3.2

```bash
# Install Ollama (macOS)
brew install ollama

# Start Ollama service
ollama serve

# Pull LLaMA 3.2 model (in a new terminal)
ollama pull llama-3.2-3b-instruct
```

### 3. Install Python Dependencies

```bash
# Navigate to project directory
cd /Users/swayam/citation-count

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 4. Download NLTK Data

The system will auto-download required NLTK data on first run, but you can pre-download:

```python
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## ⚙️ Configuration

### Data Paths

Edit `src/config.py` if your data locations differ:

```python
# Default paths (update if needed)
RAW_PAPERS_DIR = Path("/Users/swayam/Downloads/1992")
CITATIONS_FILE = Path("/Users/swayam/Downloads/1992.xlsx")
```

### LLaMA Configuration

If using a different LLaMA setup, modify in `src/config.py`:

```python
LLAMA_MODEL = "llama-3.2-3b-instruct"  # Your model name
LLAMA_API_URL = "http://localhost:11434/api/generate"  # Ollama endpoint
LLAMA_TEMPERATURE = 0.3
LLAMA_MAX_TOKENS = 200
```

### Citation Filtering

To change filtering criteria:

```python
CITATION_YEAR = 2021
CITATION_THRESHOLD = 20  # Papers with > 20 citations in 2021
```

## 🏃 Running the Pipeline

### Basic Execution

```bash
# Activate virtual environment
source venv/bin/activate

# Run pipeline
python main.py
```

### Expected Runtime

- Paper filtering: < 1 minute
- Text extraction: 1-5 minutes (depends on paper count)
- Topic extraction: 2-10 minutes (depends on LLaMA inference speed)
- Similarity computation: 1-3 minutes

## 📊 Output Files

### 1. `trending_topics_per_paper.json`

Maps each highly-cited paper to its 5 extracted topics:

```json
{
  "paper_name_1.pdf": ["quantum entanglement", "Bell's inequality", "EPR paradox", "nonlocality", "wave function collapse"],
  "paper_name_2.pdf": ["Schrödinger equation", "Hamiltonian operator", "eigenvalue problem", "potential well", "boundary conditions"]
}
```

### 2. `trending_topics_global.json`

Consolidated unique topics across all papers:

```json
{
  "topics": ["quantum entanglement", "Bell's inequality", "EPR paradox", ...]
}
```

### 3. `tfidf_similarity.csv`

TF-IDF cosine similarity scores:

```csv
paper_filename,topic,similarity_score
paper1.pdf,quantum entanglement,0.8542
paper1.pdf,Bell's inequality,0.7234
...
```

### 4. `jaccard_similarity.csv`

Token-based Jaccard similarity scores:

```csv
paper_filename,topic,similarity_score
paper1.pdf,quantum entanglement,0.1234
paper1.pdf,Bell's inequality,0.0876
...
```

## 🔍 Troubleshooting

### LLaMA Connection Error

```
Cannot connect to LLaMA API at http://localhost:11434/api/generate
```

**Solution**: Ensure Ollama is running:
```bash
ollama serve
```

### Excel Column Not Found

```
KeyError: Year column '2021' not found
```

**Solution**: Check Excel column names in `1992.xlsx`. Update `data_loader.py` if column names differ.

### PDF Extraction Fails

```
Failed to extract text from PDF
```

**Solutions**:
- Ensure PDF is not encrypted
- Try converting PDF to TXT manually
- Check PDF file integrity

### NLTK Data Missing

```
Resource stopwords not found
```

**Solution**:
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## 🛠️ Advanced Usage

### Using Custom LLaMA Endpoint

If using a remote LLaMA API:

```python
# In src/topic_extraction.py
extractor = TopicExtractor(
    api_url="https://your-llama-api.com/generate",
    model="your-model-name"
)
```

### Adjusting Topic Extraction

To modify topic constraints, edit `src/config.py`:

```python
TOPICS_PER_PAPER = 5        # Number of topics
MIN_TOPIC_WORDS = 2         # Minimum words per topic
MAX_TOPIC_WORDS = 6         # Maximum words per topic
MAX_RETRY_ATTEMPTS = 3      # Retry attempts for LLaMA
```

### Processing Subset of Papers

Modify `data_loader.py` to add additional filters:

```python
# Example: Filter by specific year range
filtered_df = self.citations_df[
    (self.citations_df['2021'] > 20) & 
    (self.citations_df['2020'] > 15)
]
```

## 📝 Logging

Comprehensive logs are saved to `logs/pipeline.log`:

- Timestamped events
- Error traces
- Progress indicators
- Summary statistics

View logs in real-time:
```bash
tail -f logs/pipeline.log
```

## 🔬 Topic Extraction Details

### LLaMA Prompt Engineering

Topics are extracted using carefully crafted prompts that:
- Enforce exactly 5 topics
- Restrict to technical/physics terminology
- Exclude generic terms
- Validate output format (JSON)

### Validation Pipeline

1. **Count validation**: Exactly 5 topics
2. **Word count validation**: 2-6 words per topic
3. **Format validation**: JSON schema compliance
4. **Auto-retry**: Up to 3 attempts if validation fails

## 📈 Performance Optimization

### For Large Datasets

1. **Batch Processing**: Process papers in batches to manage memory
2. **Parallel Extraction**: Modify to use multiprocessing for text extraction
3. **GPU Acceleration**: Use local LLaMA with GPU for faster inference

### Memory Management

Large datasets may require:
```python
# Process papers in chunks
BATCH_SIZE = 50
for i in range(0, len(papers), BATCH_SIZE):
    batch = papers[i:i+BATCH_SIZE]
    process_batch(batch)
```

## 🤝 Contributing

To extend this pipeline:

1. Add new similarity metrics in `src/similarity/`
2. Support additional file formats in `text_extraction.py`
3. Integrate different LLM providers in `topic_extraction.py`

## 📄 License

This is a research tool. Ensure compliance with data usage policies.

## 🆘 Support

For issues or questions:
1. Check `logs/pipeline.log` for detailed error messages
2. Verify data paths in `src/config.py`
3. Ensure Ollama and LLaMA 3.2 are properly installed

## ✅ Verification Checklist

Before running:
- [ ] Ollama is running (`ollama serve`)
- [ ] LLaMA 3.2 model is pulled (`ollama pull llama-3.2-3b-instruct`)
- [ ] Data paths are correct in `src/config.py`
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] NLTK data downloaded
- [ ] Excel file exists at specified path
- [ ] Paper directory exists with PDF/TXT files

---

**Ready to extract trending topics from your research papers!** 🚀
