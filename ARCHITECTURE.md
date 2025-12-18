# SYSTEM ARCHITECTURE DIAGRAM

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     CITATION COUNT TOPIC ANALYSIS                       │
│                         Production Pipeline                             │
└─────────────────────────────────────────────────────────────────────────┘

┌──────────────────┐
│   DATA SOURCES   │
├──────────────────┤
│ 1992.xlsx        │──────────┐
│ (Citations)      │          │
└──────────────────┘          │
                              │
┌──────────────────┐          │
│ /1992/*.pdf      │          │
│ /1992/*.txt      │──────────┤
│ (Full Papers)    │          │
└──────────────────┘          │
                              ▼
                    ┌──────────────────┐
                    │   STEP 1: FILTER │
                    │   DataLoader     │
                    ├──────────────────┤
                    │ • Load Excel     │
                    │ • Filter by 2021 │
                    │   citations > 20 │
                    │ • Match files    │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │   Filtered List  │
                    │   of Papers      │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │ STEP 2: EXTRACT  │
                    │  TextExtractor   │
                    ├──────────────────┤
                    │ • PDF → Text     │
                    │ • TXT → Text     │
                    │ • Error handling │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Paper Texts     │
                    │  (Full Content)  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────────────────┐
                    │ STEP 3: TOPIC EXTRACTION     │
                    │    TopicExtractor            │
                    ├──────────────────────────────┤
                    │ • Send to LLaMA 3.2         │
                    │ • Extract EXACTLY 5 topics   │
                    │ • Validate (2-6 words)      │
                    │ • Retry up to 3x            │
                    └────────┬─────────────────────┘
                             │
            ┌────────────────┴────────────────┐
            │                                 │
    ┌───────▼──────────┐          ┌─────────▼─────────┐
    │ trending_topics_ │          │ STEP 4: CONSOLIDATE│
    │ per_paper.json   │          │     Utils          │
    │                  │          ├────────────────────┤
    │ {                │          │ • Collect all      │
    │   "paper1": [...],│          │   topics           │
    │   "paper2": [...] │          │ • Deduplicate      │
    │ }                │          │   (case-insensitive)│
    └──────────────────┘          └─────────┬──────────┘
                                            │
                                  ┌─────────▼──────────┐
                                  │ trending_topics_   │
                                  │ global.json        │
                                  │                    │
                                  │ {                  │
                                  │   "topics": [...]  │
                                  │ }                  │
                                  └─────────┬──────────┘
                                            │
                    ┌───────────────────────┴──────────────┐
                    │                                      │
                    │  Process ALL papers in /1992         │
                    │  (not just highly-cited)             │
                    │                                      │
        ┌───────────▼─────────┐               ┌──────────▼─────────┐
        │ STEP 5: EXTRACT ALL │               │ STEP 6: PREPROCESS │
        │   TextExtractor     │               │  TextPreprocessor  │
        ├─────────────────────┤               ├────────────────────┤
        │ • Extract from ALL  │──────────────▶│ • Lowercase        │
        │   papers in dir     │               │ • Remove stopwords │
        │ • PDF + TXT support │               │ • Tokenize         │
        │ • Error handling    │               │ • Clean            │
        └─────────────────────┘               └──────────┬─────────┘
                                                         │
                                          ┌──────────────▼─────────────┐
                                          │    Preprocessed Texts      │
                                          │    (all papers + topics)   │
                                          └──────────┬─────────────────┘
                                                     │
                              ┌──────────────────────┴─────────────────┐
                              │                                        │
                    ┌─────────▼───────────┐              ┌────────────▼──────────┐
                    │ STEP 7: TF-IDF      │              │ STEP 8: JACCARD       │
                    │   TfidfSimilarity   │              │   JaccardSimilarity   │
                    │   Computer          │              │   Computer            │
                    ├─────────────────────┤              ├───────────────────────┤
                    │ • Vectorize corpus  │              │ • Tokenize sets       │
                    │ • Compute cosine    │              │ • Compute Jaccard     │
                    │   similarity        │              │   index               │
                    │ • Save to CSV       │              │ • Save to CSV         │
                    └─────────┬───────────┘              └───────────┬───────────┘
                              │                                      │
                    ┌─────────▼───────────┐              ┌──────────▼────────────┐
                    │ tfidf_similarity.csv│              │ jaccard_similarity.csv│
                    ├─────────────────────┤              ├───────────────────────┤
                    │ paper_filename      │              │ paper_filename        │
                    │ topic               │              │ topic                 │
                    │ similarity_score    │              │ similarity_score      │
                    └─────────────────────┘              └───────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                            SUPPORTING SYSTEMS                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐            │
│  │   config.py  │    │   utils.py   │    │ logs/        │            │
│  ├──────────────┤    ├──────────────┤    │ pipeline.log │            │
│  │ • All paths  │    │ • Logging    │    │              │            │
│  │ • Parameters │    │ • JSON I/O   │    │ • Timestamps │            │
│  │ • Thresholds │    │ • Validation │    │ • Errors     │            │
│  └──────────────┘    └──────────────┘    │ • Progress   │            │
│                                           └──────────────┘            │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────┐          │
│  │            LLaMA 3.2 (via Ollama)                        │          │
│  ├──────────────────────────────────────────────────────────┤          │
│  │ • Model: llama-3.2-3b-instruct                           │          │
│  │ • Endpoint: http://localhost:11434/api/generate          │          │
│  │ • Temperature: 0.3                                       │          │
│  │ • JSON output enforced                                   │          │
│  └──────────────────────────────────────────────────────────┘          │
└─────────────────────────────────────────────────────────────────────────┘
```

## DATA FLOW

```
Excel File ──┐
             ├──▶ Filter ──▶ Extract Text ──▶ LLaMA ──▶ Topics
PDF Files  ──┘                    │                        │
                                  │                        ▼
                                  │                  Consolidate
                                  │                        │
                                  ▼                        │
                            Extract ALL  ──▶  Preprocess ──┤
                                  │                        │
                                  └─────▶ Similarity ◀─────┘
                                         (TF-IDF + Jaccard)
                                               │
                                               ▼
                                          CSV Outputs
```

## MODULE DEPENDENCIES

```
main.py
  ├─▶ config.py
  ├─▶ utils.py
  │   └─▶ config.py
  ├─▶ data_loader.py
  │   ├─▶ config.py
  │   └─▶ utils.py
  ├─▶ text_extraction.py
  │   └─▶ utils.py
  ├─▶ topic_extraction.py
  │   ├─▶ config.py
  │   └─▶ utils.py
  ├─▶ preprocessing.py
  │   ├─▶ config.py
  │   └─▶ utils.py
  └─▶ similarity/
      ├─▶ tfidf.py
      │   ├─▶ config.py
      │   └─▶ utils.py
      └─▶ jaccard.py
          ├─▶ config.py
          └─▶ utils.py
```

## ERROR HANDLING FLOW

```
Operation
    │
    ├─▶ Try: Execute
    │     └─▶ Success ──▶ Log Info ──▶ Continue
    │
    └─▶ Except: Error
          ├─▶ Log Error (with traceback)
          ├─▶ Skip item (if in batch)
          └─▶ Or: Raise (if critical)
                  └─▶ Exit pipeline
```

## VALIDATION FLOW (Topic Extraction)

```
LLaMA Response
    │
    ├─▶ Parse JSON
    │     ├─▶ Success
    │     │     ├─▶ Count = 5? ──▶ Yes ──┐
    │     │     │                        │
    │     │     └─▶ Count ≠ 5? ──▶ No ──┤
    │     │                              │
    │     └─▶ Parse Error ───────────────┤
    │                                    │
    ├─▶ Word Count Valid? ──────────────▶│
    │   (2-6 words per topic)            │
    │                                    │
    └─▶ All Valid? ──▶ Yes ──▶ Accept   │
                  │                     │
                  └─▶ No ───────────────┘
                        │
                        ▼
                  Retry (up to 3x)
                        │
                        ├─▶ Success ──▶ Accept
                        │
                        └─▶ All retries failed
                              └─▶ Skip paper
                                    └─▶ Log error
```
