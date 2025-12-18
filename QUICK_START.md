# QUICK START GUIDE

## 🚀 Running the Pipeline in 3 Steps

### Step 1: Start Ollama (in a separate terminal)
```bash
ollama serve
```

### Step 2: Activate Environment
```bash
cd /Users/swayam/citation-count
source venv/bin/activate
```

### Step 3: Run Pipeline
```bash
python main.py
```

---

## 📋 First Time Setup

### Option A: Automated Setup
```bash
cd /Users/swayam/citation-count
bash setup.sh
```

### Option B: Manual Setup
```bash
# 1. Install Ollama
brew install ollama

# 2. Pull LLaMA model
ollama serve  # Run in separate terminal
ollama pull llama-3.2-3b-instruct

# 3. Create virtual environment
cd /Users/swayam/citation-count
python3 -m venv venv
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

---

## ✅ Pre-Flight Checklist

Before running `python main.py`, verify:

- [ ] Ollama is running (`ollama serve` in separate terminal)
- [ ] Virtual environment is activated (`source venv/bin/activate`)
- [ ] Data files exist:
  - [ ] `/Users/swayam/Downloads/1992.xlsx`
  - [ ] `/Users/swayam/Downloads/1992/` (directory with papers)
- [ ] Dependencies installed (`pip list | grep pandas`)

---

## 📊 Expected Output

After successful execution, you'll find:

```
outputs/
├── trending_topics_per_paper.json    # 5 topics per highly-cited paper
├── trending_topics_global.json       # All unique topics
├── tfidf_similarity.csv              # TF-IDF similarities
└── jaccard_similarity.csv            # Jaccard similarities

logs/
└── pipeline.log                      # Detailed execution log
```

---

## ⏱️ Estimated Runtime

| Papers | Text Extraction | Topic Extraction | Similarity | Total |
|--------|----------------|------------------|------------|-------|
| 10-50  | 1-2 min        | 3-8 min          | 1-2 min    | ~5-15 min |
| 50-200 | 2-5 min        | 10-30 min        | 2-5 min    | ~15-45 min |
| 200+   | 5-10 min       | 30-60 min        | 5-10 min   | ~45+ min |

---

## 🔍 Monitoring Progress

### Watch logs in real-time:
```bash
tail -f logs/pipeline.log
```

### Check Ollama status:
```bash
ollama list
```

---

## 🛑 Common Issues

### "Cannot connect to LLaMA API"
**Fix**: Start Ollama in a separate terminal:
```bash
ollama serve
```

### "Excel file not found"
**Fix**: Update path in `src/config.py`:
```python
CITATIONS_FILE = Path("/your/actual/path/1992.xlsx")
```

### "No papers matched criteria"
**Fix**: Check citation threshold in `src/config.py`:
```python
CITATION_THRESHOLD = 10  # Lower threshold
```

---

## 📈 Viewing Results

### Topics per paper:
```bash
cat outputs/trending_topics_per_paper.json | python -m json.tool | head -20
```

### Top similarities:
```bash
head -20 outputs/tfidf_similarity.csv
```

### Pipeline statistics:
```bash
grep "Statistics:" logs/pipeline.log
```

---

## 🔄 Re-running Pipeline

The pipeline can be re-run safely. Previous outputs will be overwritten.

To preserve results:
```bash
# Backup outputs
cp -r outputs outputs_backup_$(date +%Y%m%d_%H%M%S)

# Run pipeline
python main.py
```

---

## 🎯 Next Steps After Completion

1. **Analyze Results**:
   ```bash
   # Open outputs in your favorite tool
   open outputs/tfidf_similarity.csv
   ```

2. **Review Logs**:
   ```bash
   less logs/pipeline.log
   ```

3. **Adjust Configuration** (if needed):
   - Edit `src/config.py`
   - Re-run `python main.py`

---

## 💡 Tips

- **Large datasets**: Run overnight or use screen/tmux
- **Memory issues**: Process papers in batches (modify main.py)
- **Speed up**: Use GPU-enabled LLaMA if available
- **Debugging**: Set log level to DEBUG in src/utils.py

---

## 📞 Need Help?

1. Check `logs/pipeline.log` for detailed error messages
2. Verify all prerequisites are met (checklist above)
3. Review README.md for comprehensive documentation

---

**Happy topic extraction!** 🎓
